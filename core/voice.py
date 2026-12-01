"""
core/voice.py — AnimeVoicePipeline: Pipeline Suara In-Memory
=============================================================
Two-stage pipeline 100% di RAM (tanpa menulis file .wav ke disk):
  Stage 1 (CPU): Binary C++ piper.exe via subprocess (stdin UTF-8 -> stdout raw PCM)
  Stage 2 (GPU): RVC v2 ONNX via onnxruntime-gpu (CUDAExecutionProvider -> CPU fallback)

Fitur utama:
  - Membaca sample_rate otomatis dari konfigurasi .onnx.json milik model Piper.
  - Graceful fallback ke suara Piper (di-resample bersih) jika USE_RVC=false atau
    model RVC/HuBERT/RMVPE belum tersedia.
  - Playback streaming per blok melalui sounddevice dengan pembacaan amplitudo RMS
    secara real-time untuk lip-sync avatar (Tahap 5).
  - Kontrol interupsi instan melalui stop() & properti is_speaking.

Gunakan:
    from core.voice import AnimeVoicePipeline
    voice = AnimeVoicePipeline()
    voice.load()
    voice.speak("Halo! Aku Hana, senang ketemu kamu!")

Dependensi (install di .venv):
    pip install onnxruntime-gpu numpy scipy sounddevice soundfile python-dotenv loguru
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import sounddevice as sd
from dotenv import load_dotenv
from loguru import logger
from scipy import signal

# Resolusi path dinamis (script & `.exe` frozen) — core/paths.py
from core.paths import get_base_dir, resolve_path as _resolve_base_path

# ---------------------------------------------------------------------------
# Load .env
# ---------------------------------------------------------------------------
_PROJECT_ROOT = get_base_dir()
_ENV_PATH = _PROJECT_ROOT / ".env"
load_dotenv(dotenv_path=_ENV_PATH, override=False)


# ---------------------------------------------------------------------------
# Helpers konfigurasi .env
# ---------------------------------------------------------------------------

def _env_str(key: str, default: str) -> str:
    return os.environ.get(key, default).strip()


def _env_float(key: str, default: float) -> float:
    try:
        return float(os.environ.get(key, default))
    except (ValueError, TypeError):
        return default


def _env_int(key: str, default: int) -> int:
    try:
        return int(os.environ.get(key, default))
    except (ValueError, TypeError):
        return default


def _env_bool(key: str, default: bool) -> bool:
    raw = os.environ.get(key)
    if raw is None:
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def _resolve_path(raw_path: str) -> Path:
    """Resolve path relatif terhadap base dir (root proyek / folder `.exe`) menjadi Path absolut."""
    return _resolve_base_path(raw_path)


# ---------------------------------------------------------------------------
# Struktur metrik & audio processing helpers
# ---------------------------------------------------------------------------

@dataclass
class SynthesisMetrics:
    """Rincian waktu & info proses sintesis suara."""
    piper_ms: float = 0.0
    rvc_ms: float = 0.0
    total_ms: float = 0.0
    sample_rate: int = 22050
    audio_duration_sec: float = 0.0
    used_rvc: bool = False
    rvc_provider: str = "N/A"


def resample_audio(audio: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    """Resample audio float32 1D secara bersih menggunakan polyphase filtering."""
    if orig_sr == target_sr or len(audio) == 0:
        return audio.astype(np.float32, copy=False)
    gcd = math.gcd(orig_sr, target_sr)
    up = target_sr // gcd
    down = orig_sr // gcd
    resampled = signal.resample_poly(audio.astype(np.float32), up, down)
    return resampled.astype(np.float32, copy=False)


def _hz_to_mel_htk(freq: np.ndarray | float) -> np.ndarray | float:
    return 2595.0 * np.log10(1.0 + np.asarray(freq) / 700.0)


def _mel_to_hz_htk(mel: np.ndarray | float) -> np.ndarray | float:
    return 700.0 * (10.0 ** (np.asarray(mel) / 2595.0) - 1.0)


def _build_rmvpe_mel_filterbank(
    sr: int = 16000,
    n_fft: int = 1024,
    n_mels: int = 128,
    fmin: float = 30.0,
    fmax: float = 8000.0,
) -> np.ndarray:
    """Bangun mel filterbank (slaney-normalized) tanpa dependensi librosa."""
    fftfreqs = np.linspace(0.0, sr / 2.0, n_fft // 2 + 1)
    mel_min = _hz_to_mel_htk(fmin)
    mel_max = _hz_to_mel_htk(fmax)
    mels = np.linspace(mel_min, mel_max, n_mels + 2)
    hz = _mel_to_hz_htk(mels)

    fdiff = np.diff(hz)
    ramps = np.subtract.outer(hz, fftfreqs)

    weights = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float32)
    for i in range(n_mels):
        lower = -ramps[i] / fdiff[i]
        upper = ramps[i + 2] / fdiff[i + 1]
        weights[i] = np.maximum(0.0, np.minimum(lower, upper))

    # Slaney area normalization
    enorm = 2.0 / (hz[2:n_mels + 2] - hz[:n_mels])
    weights *= enorm[:, np.newaxis]
    return weights


def _compute_rmvpe_mel(audio_16k: np.ndarray, mel_basis: np.ndarray) -> tuple[np.ndarray, int]:
    """
    Hitung log-mel spectrogram [1, 128, T_pad] (kelipatan 32) untuk input RMVPE ONNX.
    Mengembalikan (mel_padded, n_original_frames).
    """
    n_fft = 1024
    hop_length = 160
    pad_len = n_fft // 2

    padded_wave = np.pad(audio_16k.astype(np.float32), (pad_len, pad_len), mode="reflect")
    window = np.hanning(n_fft + 1)[:-1].astype(np.float32)

    n_frames = 1 + (len(padded_wave) - n_fft) // hop_length
    frames = np.lib.stride_tricks.sliding_window_view(padded_wave, n_fft)[::hop_length][:n_frames]
    spec = np.fft.rfft(frames * window, axis=-1)
    mag = np.abs(spec).astype(np.float32)

    mel = np.dot(mel_basis, mag.T)  # [128, n_frames]
    log_mel = np.log(np.clip(mel, a_min=1e-5, a_max=None))

    # RMVPE U-Net memerlukan dimensi waktu kelipatan 32
    pad_frames = (32 - (n_frames % 32)) % 32
    if pad_frames > 0:
        log_mel = np.pad(log_mel, ((0, 0), (0, pad_frames)), mode="constant")

    return log_mel[np.newaxis, :, :].astype(np.float32), n_frames


def _decode_rmvpe_salience(salience: np.ndarray, thred: float = 0.03) -> np.ndarray:
    """Decode output salience RMVPE [T, 360] ke frekuensi f0 (Hz)."""
    cents_mapping = 20.0 * np.arange(360, dtype=np.float32) + 1997.3794084376191
    center = np.argmax(salience, axis=1)
    idx = np.arange(salience.shape[0])

    # Ambil jendela 9 bin di sekitar puncak untuk rata-rata berbobot
    offsets = np.arange(-4, 5)
    bins = np.clip(center[:, None] + offsets[None, :], 0, 359)
    sal_win = salience[idx[:, None], bins]
    cents_win = cents_mapping[bins]

    # Mask bin yang berada di luar batas [0, 359]
    valid_mask = ((center[:, None] + offsets[None, :]) >= 0) & ((center[:, None] + offsets[None, :]) < 360)
    sal_win = sal_win * valid_mask

    weight_sum = np.sum(sal_win, axis=1)
    cents_pred = np.sum(sal_win * cents_win, axis=1) / np.maximum(weight_sum, 1e-9)

    max_sal = np.max(salience, axis=1)
    cents_pred[max_sal <= thred] = 0.0

    f0 = np.zeros_like(cents_pred, dtype=np.float32)
    voiced = cents_pred > 0
    f0[voiced] = 10.0 * (2.0 ** (cents_pred[voiced] / 1200.0))
    return f0


# ---------------------------------------------------------------------------
# AnimeVoicePipeline
# ---------------------------------------------------------------------------

class AnimeVoicePipeline:
    """
    Pipeline TTS In-Memory: Piper C++ (CPU) -> RVC v2 ONNX (GPU CUDA).

    Semua pemrosesan audio dilakukan di RAM tanpa menyentuh file sementara di disk.
    Mendukung fallback otomatis ke output suara Piper jika USE_RVC=false atau
    file model RVC/HuBERT/RMVPE belum tersedia.
    """

    def __init__(self) -> None:
        # Konfigurasi Piper
        self.piper_exe_path: Path = _resolve_path(_env_str("PIPER_EXE_PATH", "bin/piper/piper.exe"))
        self.piper_model_path: Path = _resolve_path(
            _env_str("PIPER_MODEL_PATH", "models/piper/id_ID-news_tts-medium.onnx")
        )
        self.length_scale: float = _env_float("PIPER_LENGTH_SCALE", 1.0)
        self.piper_sample_rate: int = self._read_piper_sample_rate()

        # Konfigurasi RVC ONNX
        self.use_rvc: bool = _env_bool("USE_RVC", False)
        self.rvc_model_path: Path = _resolve_path(_env_str("RVC_MODEL_PATH", "models/rvc/karakter.onnx"))
        self.rvc_hubert_path: Path = _resolve_path(_env_str("RVC_HUBERT_PATH", "models/rvc/hubert_base.onnx"))
        self.rvc_rmvpe_path: Path = _resolve_path(_env_str("RVC_RMVPE_PATH", "models/rvc/rmvpe.onnx"))
        self.pitch_shift: float = _env_float("RVC_PITCH_SHIFT", 12.0)
        self.rvc_sample_rate: int = _env_int("RVC_SAMPLE_RATE", 40000)

        # Konfigurasi output audio
        self.output_device: Optional[int | str] = self._parse_output_device(
            _env_str("AUDIO_OUTPUT_DEVICE", "")
        )

        # ONNX sessions (diisi oleh load())
        self._ort_providers: list[str] = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        self._rvc_session = None
        self._hubert_session = None
        self._rmvpe_session = None
        self._rvc_ready: bool = False
        self._active_provider: str = "N/A"
        self._mel_basis: np.ndarray = _build_rmvpe_mel_filterbank()

        # State playback & lip-sync
        self._speaking_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._is_speaking: bool = False
        self._current_rms: float = 0.0
        self._active_stream: Optional[sd.OutputStream] = None
        self._loaded: bool = False

        logger.debug(
            f"AnimeVoicePipeline init: piper={self.piper_exe_path.name} "
            f"sr={self.piper_sample_rate}Hz | use_rvc={self.use_rvc} "
            f"pitch_shift={self.pitch_shift:+g}"
        )

    # ------------------------------------------------------------------
    # Config readers
    # ------------------------------------------------------------------

    def _read_piper_sample_rate(self) -> int:
        """Baca sample_rate otomatis dari file konfigurasi .onnx.json milik model Piper."""
        json_path = Path(f"{self.piper_model_path}.json")
        if not json_path.is_file():
            logger.debug(f"File config Piper tidak ditemukan ({json_path}), default 22050 Hz.")
            return 22050

        try:
            with json_path.open("r", encoding="utf-8") as f:
                cfg = json.load(f)
            sr = int(cfg.get("audio", {}).get("sample_rate", 22050))
            logger.debug(f"Sample rate Piper dari {json_path.name}: {sr} Hz")
            return sr
        except Exception as e:
            logger.warning(f"Gagal membaca sample_rate dari {json_path}: {e}. Pakai 22050 Hz.")
            return 22050

    @staticmethod
    def _parse_output_device(raw: str) -> Optional[int | str]:
        if not raw:
            return None
        try:
            return int(raw)
        except ValueError:
            return raw

    # ------------------------------------------------------------------
    # Properties & Lip-Sync Amplitude Helpers
    # ------------------------------------------------------------------

    @property
    def is_speaking(self) -> bool:
        """True saat karakter sedang memutar suara."""
        return self._is_speaking

    @property
    def current_rms(self) -> float:
        """Amplitudo RMS blok audio yang sedang diputar (0.0 - 1.0) untuk lip-sync."""
        return self._current_rms

    @property
    def active_provider(self) -> str:
        """ExecutionProvider ONNX yang aktif pada sesi RVC."""
        return self._active_provider

    @property
    def rvc_ready(self) -> bool:
        """True jika RVC ONNX siap digunakan untuk inferensi."""
        return self._rvc_ready

    @staticmethod
    def compute_rms(audio_block: np.ndarray) -> float:
        """Hitung amplitudo RMS satu blok audio float32 (untuk lip-sync)."""
        if audio_block.size == 0:
            return 0.0
        return float(np.sqrt(np.mean(np.square(audio_block, dtype=np.float32))))

    # ------------------------------------------------------------------
    # Load models
    # ------------------------------------------------------------------

    def load(self) -> None:
        """
        Verifikasi binary Piper dan muat sesi ONNX (RVC, HuBERT, RMVPE) jika USE_RVC=true.
        Jika model RVC tidak tersedia atau USE_RVC=false, siapkan mode fallback ke Piper.
        """
        if self._loaded:
            logger.warning("AnimeVoicePipeline sudah dimuat, skip load().")
            return

        # Re-read sample rate (jika file .onnx.json baru ditempatkan)
        self.piper_sample_rate = self._read_piper_sample_rate()

        if not self.piper_exe_path.is_file():
            logger.warning(f"piper.exe tidak ditemukan di {self.piper_exe_path}")
        if not self.piper_model_path.is_file():
            logger.warning(f"Model Piper tidak ditemukan di {self.piper_model_path}")

        self._rvc_ready = False
        self._active_provider = "Piper-Only (RVC disabled)"

        if not self.use_rvc:
            logger.info("USE_RVC=false — menggunakan output Piper TTS langsung.")
            self._loaded = True
            return

        missing = [
            p for p in (self.rvc_model_path, self.rvc_hubert_path, self.rvc_rmvpe_path)
            if not p.is_file()
        ]
        if missing:
            missing_names = ", ".join(p.name for p in missing)
            logger.warning(
                f"File model RVC belum lengkap ({missing_names}). "
                "Graceful fallback ke suara Piper asli."
            )
            self._active_provider = "Fallback (Piper-Only)"
            self._loaded = True
            return

        import onnxruntime as ort

        available = ort.get_available_providers()
        providers = [p for p in self._ort_providers if p in available]
        if not providers:
            providers = ["CPUExecutionProvider"]

        logger.info(f"Memuat RVC ONNX sessions dengan prioritas provider: {providers}")
        t0 = time.perf_counter()
        try:
            sess_opts = ort.SessionOptions()
            sess_opts.log_severity_level = 3

            self._hubert_session = ort.InferenceSession(
                str(self.rvc_hubert_path), sess_options=sess_opts, providers=providers
            )
            self._rmvpe_session = ort.InferenceSession(
                str(self.rvc_rmvpe_path), sess_options=sess_opts, providers=providers
            )
            self._rvc_session = ort.InferenceSession(
                str(self.rvc_model_path), sess_options=sess_opts, providers=providers
            )

            active_list = self._rvc_session.get_providers()
            self._active_provider = active_list[0] if active_list else "Unknown"
            self._rvc_ready = True

            elapsed_ms = (time.perf_counter() - t0) * 1000
            if "CUDAExecutionProvider" in active_list:
                logger.success(
                    f"RVC v2 ONNX siap di GPU ({self._active_provider}) dalam {elapsed_ms:.0f} ms"
                )
            else:
                logger.warning(
                    f"CUDAExecutionProvider tidak aktif; RVC berjalan di {self._active_provider} "
                    f"({elapsed_ms:.0f} ms)"
                )
        except Exception as e:
            logger.error(f"Gagal memuat model RVC ONNX: {e}. Fallback ke suara Piper asli.")
            self._rvc_session = None
            self._hubert_session = None
            self._rmvpe_session = None
            self._rvc_ready = False
            self._active_provider = "Fallback (Piper-Only)"

        self._loaded = True

    # ------------------------------------------------------------------
    # Stage 1: Piper C++ Subprocess (In-Memory)
    # ------------------------------------------------------------------

    def _synthesize_piper(self, text: str) -> tuple[np.ndarray, int]:
        """
        Jalankan binary C++ piper.exe via subprocess dan tangkap raw PCM 16-bit
        langsung dari stdout di memori.
        """
        if not self.piper_exe_path.is_file():
            raise FileNotFoundError(
                f"Binary piper.exe tidak ditemukan di: {self.piper_exe_path}"
            )
        if not self.piper_model_path.is_file():
            raise FileNotFoundError(
                f"Model Piper .onnx tidak ditemukan di: {self.piper_model_path}"
            )

        cmd = [
            str(self.piper_exe_path),
            "--model",
            str(self.piper_model_path),
            "--length_scale",
            str(self.length_scale),
            "--output-raw",
        ]

        creationflags = 0x08000000 if os.name == "nt" else 0  # CREATE_NO_WINDOW
        proc = subprocess.run(
            cmd,
            input=text.strip().encode("utf-8"),
            capture_output=True,
            cwd=str(self.piper_exe_path.parent),
            creationflags=creationflags,
            check=False,
        )

        if proc.returncode != 0:
            err_msg = proc.stderr.decode("utf-8", errors="replace").strip()
            raise RuntimeError(
                f"piper.exe gagal (exit code {proc.returncode}): {err_msg}"
            )

        if not proc.stdout:
            raise RuntimeError("piper.exe mengembalikan output audio kosong.")

        # Pastikan panjang byte kelipatan 2 (16-bit PCM)
        raw_bytes = proc.stdout
        usable_len = len(raw_bytes) - (len(raw_bytes) % 2)
        pcm_int16 = np.frombuffer(raw_bytes[:usable_len], dtype=np.int16)
        audio_f32 = pcm_int16.astype(np.float32) / 32768.0
        return audio_f32, self.piper_sample_rate

    # ------------------------------------------------------------------
    # Stage 2: RVC v2 ONNX GPU Conversion (In-Memory)
    # ------------------------------------------------------------------

    def _extract_hubert_features(self, audio_16k: np.ndarray) -> np.ndarray:
        """Ekstrak fitur ContentVec/HuBERT [1, T_2x, 768] dari audio 16kHz."""
        inp_meta = self._hubert_session.get_inputs()[0]
        inp_name = inp_meta.name
        inp_shape = inp_meta.shape

        if len(inp_shape) == 3:
            # Beberapa export ContentVec menggunakan [1, 1, T]
            hubert_inp = audio_16k[np.newaxis, np.newaxis, :].astype(np.float32)
        else:
            hubert_inp = audio_16k[np.newaxis, :].astype(np.float32)

        feats = self._hubert_session.run(None, {inp_name: hubert_inp})[0]
        # RVC v2 melakukan upsampling 2x pada dimensi waktu (50Hz -> 100Hz)
        feats_2x = np.repeat(feats, 2, axis=1).astype(np.float32)
        return feats_2x

    def _extract_rmvpe_f0(self, audio_16k: np.ndarray) -> np.ndarray:
        """Ekstrak kurva pitch f0 (Hz) 100Hz menggunakan RMVPE ONNX."""
        inp_meta = self._rmvpe_session.get_inputs()[0]
        inp_name = inp_meta.name
        inp_shape = inp_meta.shape

        n_frames_expected = len(audio_16k) // 160 + 1

        if len(inp_shape) == 2:
            # Varian RMVPE ONNX yang menerima waveform mentah [1, T]
            raw_out = self._rmvpe_session.run(
                None, {inp_name: audio_16k[np.newaxis, :].astype(np.float32)}
            )[0]
            if raw_out.ndim == 3:
                return _decode_rmvpe_salience(raw_out[0])
            return np.squeeze(raw_out).astype(np.float32)

        # Varian standar RMVPE ONNX yang menerima log-mel spectrogram [1, 128, T_pad]
        mel_inp, valid_frames = _compute_rmvpe_mel(audio_16k, self._mel_basis)
        if len(inp_shape) == 4:
            mel_inp = mel_inp[:, np.newaxis, :, :]

        feed = {inp_name: mel_inp}
        # Beberapa export RMVPE menyertakan input 'thred'
        if len(self._rmvpe_session.get_inputs()) > 1:
            thred_name = self._rmvpe_session.get_inputs()[1].name
            feed[thred_name] = np.array([0.03], dtype=np.float32)

        raw_out = self._rmvpe_session.run(None, feed)[0]
        if raw_out.ndim == 3:
            salience = raw_out[0][:valid_frames]
            return _decode_rmvpe_salience(salience)

        f0 = np.squeeze(raw_out).astype(np.float32)
        return f0[:max(valid_frames, n_frames_expected)]

    @staticmethod
    def _quantize_pitch(f0: np.ndarray, pitch_shift: float) -> tuple[np.ndarray, np.ndarray]:
        """Geser nada (semitone) dan kuantisasi ke skala mel RVC (1..255, 0=unvoiced)."""
        pitchf = f0.copy().astype(np.float32)
        if pitch_shift != 0.0:
            voiced = pitchf > 0.0
            pitchf[voiced] *= 2.0 ** (pitch_shift / 12.0)

        f0_min = 50.0
        f0_max = 1100.0
        f0_mel_min = 1127.0 * np.log(1.0 + f0_min / 700.0)
        f0_mel_max = 1127.0 * np.log(1.0 + f0_max / 700.0)

        f0_mel = np.zeros_like(pitchf, dtype=np.float32)
        voiced = pitchf > 0.0
        f0_mel[voiced] = 1127.0 * np.log(1.0 + pitchf[voiced] / 700.0)
        f0_mel[voiced] = (f0_mel[voiced] - f0_mel_min) * 254.0 / (f0_mel_max - f0_mel_min) + 1.0
        f0_mel[voiced & (f0_mel <= 1.0)] = 1.0
        f0_mel[f0_mel > 255.0] = 255.0

        pitch = np.rint(f0_mel).astype(np.int64)
        pitch[~voiced] = 0
        return pitch[np.newaxis, :], pitchf[np.newaxis, :]

    def _convert_rvc_onnx(self, audio_f32: np.ndarray, src_sr: int) -> tuple[np.ndarray, int]:
        """
        Konversi audio Piper menjadi suara karakter anime dengan RVC v2 ONNX.
        Jika USE_RVC=false atau sesi RVC belum siap, lakukan graceful fallback ke
        suara Piper yang di-resample bersih.
        """
        if not self.use_rvc or not self._rvc_ready:
            # Graceful fallback: kembalikan audio Piper (resample hanya jika berbeda)
            return audio_f32.astype(np.float32, copy=False), src_sr

        # Resample ke 16kHz untuk HuBERT dan RMVPE
        audio_16k = resample_audio(audio_f32, src_sr, 16000)
        if len(audio_16k) < 320:
            return audio_f32.astype(np.float32, copy=False), src_sr

        # Peak normalize ringan sebelum ekstraksi fitur
        peak = float(np.max(np.abs(audio_16k)))
        if peak > 1.0:
            audio_16k = audio_16k / peak

        # 1. Ekstraksi fitur HuBERT/ContentVec [1, T_h, 768]
        phone = self._extract_hubert_features(audio_16k)

        # 2. Ekstraksi pitch RMVPE [T_p] + kuantisasi pitch
        f0 = self._extract_rmvpe_f0(audio_16k)
        pitch, pitchf = self._quantize_pitch(f0, self.pitch_shift)

        # Samakan panjang frame antar tensor
        min_len = min(phone.shape[1], pitch.shape[1])
        if min_len <= 0:
            logger.warning("Panjang frame RVC=0, fallback ke suara Piper.")
            return audio_f32, src_sr

        phone = phone[:, :min_len, :]
        pitch = pitch[:, :min_len]
        pitchf = pitchf[:, :min_len]
        phone_lengths = np.array([min_len], dtype=np.int64)
        ds = np.array([0], dtype=np.int64)

        # Dimensi noise random 'rnd' (standar RVC v2 = [1, 192, min_len])
        rnd_channels = 192
        for inp in self._rvc_session.get_inputs():
            if inp.name == "rnd" and len(inp.shape) == 3 and isinstance(inp.shape[1], int):
                rnd_channels = inp.shape[1]
                break
        rnd = np.random.randn(1, rnd_channels, min_len).astype(np.float32)

        all_inputs = {
            "phone": phone,
            "phone_lengths": phone_lengths,
            "pitch": pitch,
            "pitchf": pitchf,
            "ds": ds,
            "rnd": rnd,
        }
        expected_names = {inp.name for inp in self._rvc_session.get_inputs()}
        feed_dict = {k: v for k, v in all_inputs.items() if k in expected_names}

        out_audio = self._rvc_session.run(None, feed_dict)[0]
        converted = np.squeeze(out_audio).astype(np.float32)

        # Cegah clipping
        max_amp = float(np.max(np.abs(converted))) if converted.size else 0.0
        if max_amp > 0.98:
            converted = converted * (0.98 / max_amp)

        return converted, self.rvc_sample_rate

    # ------------------------------------------------------------------
    # Full Synthesis Pipeline (Tanpa Playback)
    # ------------------------------------------------------------------

    def synthesize(self, text: str) -> tuple[np.ndarray, int, SynthesisMetrics]:
        """
        Jalankan Piper -> RVC (jika aktif) dan kembalikan (audio_float32, sample_rate, metrics).
        Berguna untuk pengujian latensi terpisah atau pre-buffering.
        """
        if not self._loaded:
            self.load()

        if not text or not text.strip():
            return np.zeros(0, dtype=np.float32), self.piper_sample_rate, SynthesisMetrics()

        t_start = time.perf_counter()

        # Stage 1: Piper CPU
        t_piper0 = time.perf_counter()
        piper_audio, piper_sr = self._synthesize_piper(text)
        piper_ms = (time.perf_counter() - t_piper0) * 1000.0

        # Stage 2: RVC ONNX GPU (atau graceful fallback)
        t_rvc0 = time.perf_counter()
        used_rvc = self.use_rvc and self._rvc_ready
        final_audio, final_sr = self._convert_rvc_onnx(piper_audio, piper_sr)
        rvc_ms = (time.perf_counter() - t_rvc0) * 1000.0 if used_rvc else 0.0

        total_ms = (time.perf_counter() - t_start) * 1000.0
        duration_sec = len(final_audio) / float(final_sr) if final_sr > 0 else 0.0

        metrics = SynthesisMetrics(
            piper_ms=piper_ms,
            rvc_ms=rvc_ms,
            total_ms=total_ms,
            sample_rate=final_sr,
            audio_duration_sec=duration_sec,
            used_rvc=used_rvc,
            rvc_provider=self._active_provider,
        )
        return final_audio, final_sr, metrics

    # ------------------------------------------------------------------
    # Playback & Kontrol Interupsi
    # ------------------------------------------------------------------

    def play_audio(
        self,
        audio: np.ndarray,
        sample_rate: int,
        on_amplitude: Optional[Callable[[float], None]] = None,
        block_ms: int = 25,
    ) -> None:
        """
        Putar array audio float32 ke speaker per blok sehingga RMS real-time
        dapat dibaca dan playback dapat diinterupsi kapan saja lewat stop().
        """
        if audio.size == 0:
            return

        audio_mono = np.asarray(audio, dtype=np.float32).reshape(-1)
        block_size = max(128, int(sample_rate * block_ms / 1000))

        self._stop_event.clear()
        self._is_speaking = True
        self._current_rms = 0.0

        try:
            with sd.OutputStream(
                samplerate=sample_rate,
                channels=1,
                dtype="float32",
                blocksize=block_size,
                device=self.output_device,
            ) as stream:
                self._active_stream = stream
                total_samples = len(audio_mono)

                for start in range(0, total_samples, block_size):
                    if self._stop_event.is_set():
                        logger.debug("Playback diinterupsi oleh stop().")
                        break

                    end = min(start + block_size, total_samples)
                    block = audio_mono[start:end]

                    rms = self.compute_rms(block)
                    self._current_rms = rms
                    if on_amplitude is not None:
                        try:
                            on_amplitude(rms)
                        except Exception as cb_err:
                            logger.warning(f"on_amplitude callback error: {cb_err}")

                    stream.write(block.reshape(-1, 1))
        finally:
            self._active_stream = None
            self._is_speaking = False
            self._current_rms = 0.0
            if on_amplitude is not None:
                try:
                    on_amplitude(0.0)
                except Exception:
                    pass

    def speak(
        self,
        text: str,
        on_amplitude: Optional[Callable[[float], None]] = None,
        blocking: bool = True,
    ) -> Optional[SynthesisMetrics]:
        """
        Sintesis teks lalu putar langsung ke speaker.
        Jika blocking=False, playback dijalankan di background thread.
        """
        audio, sr, metrics = self.synthesize(text)
        if audio.size == 0:
            return metrics

        logger.info(
            f"TTS siap: Piper={metrics.piper_ms:.0f}ms | "
            f"RVC={metrics.rvc_ms:.0f}ms ({metrics.rvc_provider}) | "
            f"Total={metrics.total_ms:.0f}ms | Durasi={metrics.audio_duration_sec:.2f}s"
        )

        if blocking:
            with self._speaking_lock:
                self.play_audio(audio, sr, on_amplitude=on_amplitude)
        else:
            def _bg_play() -> None:
                with self._speaking_lock:
                    self.play_audio(audio, sr, on_amplitude=on_amplitude)

            t = threading.Thread(target=_bg_play, daemon=True)
            t.start()

        return metrics

    def stop(self) -> None:
        """Hentikan playback suara seketika (untuk fitur interupsi)."""
        self._stop_event.set()
        try:
            sd.stop()
        except Exception as e:
            logger.debug(f"sd.stop() warning: {e}")

        stream = self._active_stream
        if stream is not None:
            try:
                stream.abort()
            except Exception:
                pass

        self._is_speaking = False
        self._current_rms = 0.0
        logger.debug("AnimeVoicePipeline.stop() dipanggil.")

    def __repr__(self) -> str:
        return (
            f"AnimeVoicePipeline(use_rvc={self.use_rvc}, "
            f"rvc_ready={self._rvc_ready}, "
            f"provider={self._active_provider!r})"
        )
