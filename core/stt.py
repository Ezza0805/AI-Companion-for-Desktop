"""
core/stt.py — LocalEar: Modul STT Hands-Free
=============================================
Pipeline: Silero VAD (ONNX) → Faster-Whisper (CPU, int8)

Fitur utama:
  - 100% CPU, tanpa simpan file .wav ke disk (semua in-memory via numpy array).
  - Pre-speech ring buffer (~0.3 detik) agar suku kata awal tidak terpotong.
  - Auto-stop berdasarkan SILENCE_TIMEOUT saat pengguna diam.
  - threading.Event stop_event untuk interupsi eksternal (misal: TTS sedang bicara).
  - Method detect_voice_activity(chunk) tersedia untuk penggunaan satuan.

Gunakan:
    from core.stt import LocalEar
    ear = LocalEar()
    ear.load()
    text = ear.listen()

Dependensi (install di .venv):
    pip install silero-vad faster-whisper sounddevice numpy python-dotenv loguru
"""

from __future__ import annotations

import os
import threading
import time
from collections import deque
from pathlib import Path
from typing import Optional

import numpy as np

# ---------------------------------------------------------------------------
# Setup dotenv & logger lebih awal, sebelum import berat
# ---------------------------------------------------------------------------
from dotenv import load_dotenv
from loguru import logger

# Cari .env di root proyek / folder `.exe` (path dinamis — core/paths.py)
from core.paths import get_base_dir

_ENV_PATH = get_base_dir() / ".env"
load_dotenv(dotenv_path=_ENV_PATH, override=False)

# ---------------------------------------------------------------------------
# Lazy imports berat (hanya di-load saat LocalEar.load() dipanggil)
# ---------------------------------------------------------------------------
# silero_vad, faster_whisper, sounddevice


# ---------------------------------------------------------------------------
# Konstanta & helper
# ---------------------------------------------------------------------------

def _env_int(key: str, default: int) -> int:
    try:
        return int(os.environ.get(key, default))
    except ValueError:
        return default


def _env_float(key: str, default: float) -> float:
    try:
        return float(os.environ.get(key, default))
    except ValueError:
        return default


def _env_str(key: str, default: str) -> str:
    return os.environ.get(key, default).strip()


# ---------------------------------------------------------------------------
# LocalEar
# ---------------------------------------------------------------------------

class LocalEar:
    """
    Modul STT hands-free dengan Silero VAD (ONNX) + Faster-Whisper (CPU, int8).

    Alur kerja listen():
        1. Buka stream audio dari mikrofon pada 16000 Hz / 512 sampel per chunk.
        2. Simpan audio terakhir ke pre-speech ring buffer (0.3 detik).
        3. Saat Silero VAD mendeteksi suara (p >= VAD_THRESHOLD):
             - Flush ring buffer ke audio_buffer (agar suku kata awal tidak hilang).
             - Terus rekam sampai VAD tidak aktif >= SILENCE_TIMEOUT detik.
        4. Rekaman selesai → transkripsikan dengan Faster-Whisper.
        5. Kembalikan teks transkripsi sebagai string.
    """

    def __init__(self) -> None:
        # Konfigurasi dari .env
        self.model_size:        str   = _env_str("WHISPER_MODEL_SIZE", "base")
        self.device:            str   = _env_str("STT_DEVICE", "cpu")
        self.compute_type:      str   = _env_str("STT_COMPUTE_TYPE", "int8")
        self.cpu_threads:       int   = _env_int("STT_CPU_THREADS", 4)
        self.vad_threshold:     float = _env_float("VAD_THRESHOLD", 0.5)
        self.silence_timeout:   float = _env_float("SILENCE_TIMEOUT", 0.7)
        self.pre_speech_sec:    float = _env_float("PRE_SPEECH_BUFFER_SEC", 0.3)
        self.sample_rate:       int   = _env_int("AUDIO_SAMPLE_RATE", 16000)
        self.chunk_size:        int   = _env_int("AUDIO_CHUNK_SIZE", 512)
        self.mic_device_index:  Optional[int] = (
            None if _env_int("MIC_DEVICE_INDEX", -1) < 0
            else _env_int("MIC_DEVICE_INDEX", -1)
        )

        # State — diisi oleh load()
        self._vad_model         = None   # Silero VAD callable
        self._whisper_model     = None   # CTranslate2 WhisperModel
        self._loaded:   bool    = False

        # Ukuran ring buffer dalam jumlah chunk
        self._ring_size: int = max(
            1,
            int(self.pre_speech_sec * self.sample_rate / self.chunk_size)
        )

        logger.debug(
            f"LocalEar init: model={self.model_size} device={self.device} "
            f"compute={self.compute_type} threads={self.cpu_threads} "
            f"vad_threshold={self.vad_threshold} silence={self.silence_timeout}s "
            f"ring_buf={self._ring_size} chunks ({self.pre_speech_sec}s)"
        )

    # ------------------------------------------------------------------
    # Load models
    # ------------------------------------------------------------------

    def load(self) -> None:
        """
        Muat Silero VAD (ONNX) dan Faster-Whisper ke RAM.
        Panggil sekali di startup sebelum listen().
        """
        if self._loaded:
            logger.warning("LocalEar sudah dimuat, skip load().")
            return

        # --- Silero VAD ---
        logger.info("Memuat Silero VAD (ONNX=True)...")
        t0 = time.perf_counter()
        try:
            from silero_vad import load_silero_vad
            # onnx=True: menggunakan backend ONNX Runtime, bukan PyTorch penuh
            # → hemat RAM ~300-400 MB dibanding PyTorch
            self._vad_model = load_silero_vad(onnx=True)
            logger.success(
                f"Silero VAD (ONNX) dimuat dalam {(time.perf_counter()-t0)*1000:.0f} ms"
            )
        except TypeError:
            # Versi lama silero-vad tidak mendukung parameter onnx=
            logger.warning("silero-vad versi ini tidak support onnx=True, fallback ke PyTorch.")
            from silero_vad import load_silero_vad
            self._vad_model = load_silero_vad()
            logger.success(
                f"Silero VAD (PyTorch) dimuat dalam {(time.perf_counter()-t0)*1000:.0f} ms"
            )
        except Exception as e:
            logger.error(f"Gagal memuat Silero VAD: {e}")
            raise

        # --- Faster-Whisper ---
        logger.info(
            f"Memuat Faster-Whisper '{self.model_size}' "
            f"(device={self.device}, compute_type={self.compute_type}, "
            f"cpu_threads={self.cpu_threads})..."
        )
        t0 = time.perf_counter()
        try:
            from faster_whisper import WhisperModel
            self._whisper_model = WhisperModel(
                self.model_size,
                device=self.device,
                compute_type=self.compute_type,
                cpu_threads=self.cpu_threads,
                # download_root default: ~/.cache/huggingface/hub
            )
            logger.success(
                f"Faster-Whisper '{self.model_size}' dimuat dalam "
                f"{(time.perf_counter()-t0)*1000:.0f} ms"
            )
        except Exception as e:
            logger.error(f"Gagal memuat Faster-Whisper: {e}")
            raise

        self._loaded = True

    # ------------------------------------------------------------------
    # VAD helper (tersedia untuk penggunaan satuan / interrupsi)
    # ------------------------------------------------------------------

    def detect_voice_activity(self, chunk: np.ndarray) -> float:
        """
        Deteksi apakah chunk audio mengandung suara.

        Args:
            chunk: numpy array float32, panjang tepat self.chunk_size (512 sampel).
                   Nilai harus dalam rentang [-1.0, 1.0].

        Returns:
            float: probabilitas suara (0.0 - 1.0).
                   >= self.vad_threshold dianggap aktif berbicara.

        Raises:
            RuntimeError: jika load() belum dipanggil.
        """
        if not self._loaded:
            raise RuntimeError("LocalEar belum dimuat. Panggil load() terlebih dahulu.")

        import torch
        # Silero VAD mengharapkan tensor 1D float32
        tensor = torch.from_numpy(chunk.astype(np.float32))
        with torch.no_grad():
            prob = self._vad_model(tensor, self.sample_rate).item()
        return prob

    # ------------------------------------------------------------------
    # Transkrip audio buffer (in-memory, tanpa disk I/O)
    # ------------------------------------------------------------------

    def transcribe(
        self,
        audio: np.ndarray,
        language: str = "id",
        beam_size: int = 1,
    ) -> tuple[str, float]:
        """
        Transkripsikan array audio numpy ke teks.

        Args:
            audio:     numpy array float32 (1D), 16000 Hz.
            language:  kode bahasa untuk Whisper (default "id" = Indonesia).
            beam_size: ukuran beam search. 1 = greedy, paling cepat di CPU.

        Returns:
            tuple[str, float]: (teks_transkripsi, durasi_inferensi_detik)

        Raises:
            RuntimeError: jika load() belum dipanggil.
        """
        if not self._loaded:
            raise RuntimeError("LocalEar belum dimuat. Panggil load() terlebih dahulu.")

        if len(audio) == 0:
            logger.warning("transcribe() dipanggil dengan audio kosong.")
            return "", 0.0

        t0 = time.perf_counter()
        segments, _info = self._whisper_model.transcribe(
            audio.astype(np.float32),
            language=language,
            beam_size=beam_size,
            vad_filter=True,          # filter internal Whisper, lapisan ke-2 selain Silero
            vad_parameters={
                "threshold": self.vad_threshold,
                "min_silence_duration_ms": int(self.silence_timeout * 1000),
            },
            condition_on_previous_text=False,  # hemat RAM: tidak simpan context sebelumnya
        )

        # Faster-Whisper mengembalikan generator — kumpulkan semua segmen
        texts: list[str] = [seg.text.strip() for seg in segments]
        full_text = " ".join(texts).strip()
        elapsed = time.perf_counter() - t0

        logger.debug(
            f"Transkripsi selesai: {elapsed*1000:.0f} ms | "
            f"audio={len(audio)/self.sample_rate:.2f}s | '{full_text}'"
        )
        return full_text, elapsed

    # ------------------------------------------------------------------
    # Listen: rekam + transkrip satu utterance
    # ------------------------------------------------------------------

    def listen(
        self,
        language: str = "id",
        beam_size: int = 1,
        stop_event: Optional[threading.Event] = None,
        on_speech_start: Optional[callable] = None,
    ) -> str:
        """
        Rekam satu utterance (dari mulai bicara sampai diam) dan kembalikan transkripsi.

        Args:
            language:        kode bahasa Whisper (default "id").
            beam_size:       ukuran beam search (default 1 = greedy, tercepat).
            stop_event:      threading.Event opsional. Jika di-set() dari thread lain,
                             listen() akan berhenti dan mengembalikan string kosong.
                             Berguna untuk interupsi saat karakter sedang bicara (TTS).
            on_speech_start: callback opsional (callable tanpa argumen), dipanggil
                             tepat saat VAD pertama kali mendeteksi suara.
                             Berguna untuk mengirim sinyal "sedang mendengar" ke UI.

        Returns:
            str: teks transkripsi, atau "" jika diinterupsi / tidak ada suara.

        Raises:
            RuntimeError: jika load() belum dipanggil.
        """
        if not self._loaded:
            raise RuntimeError("LocalEar belum dimuat. Panggil load() terlebih dahulu.")

        import sounddevice as sd
        import torch

        # Ring buffer pra-suara: simpan chunk sebelum VAD aktif
        # Saat VAD aktif, flush semua chunk ini ke audio_buffer
        ring_buffer: deque[np.ndarray] = deque(maxlen=self._ring_size)

        # Buffer utama: audio yang akan ditranskripsikan
        audio_buffer: list[np.ndarray] = []

        is_speaking      = False
        silence_start: Optional[float] = None
        speech_started   = False  # untuk trigger on_speech_start callback

        logger.info("Mendengarkan... (bicara dalam Bahasa Indonesia)")

        try:
            with sd.InputStream(
                samplerate=self.sample_rate,
                channels=1,
                dtype="float32",
                blocksize=self.chunk_size,
                device=self.mic_device_index,
            ) as stream:
                while True:
                    # Cek interupsi eksternal
                    if stop_event is not None and stop_event.is_set():
                        logger.info("listen() diinterupsi via stop_event.")
                        return ""

                    # Baca satu chunk dari mikrofon
                    raw, _overflowed = stream.read(self.chunk_size)
                    chunk = raw[:, 0]  # ambil channel pertama (mono) → shape (512,)

                    # Hitung probabilitas suara dari Silero VAD
                    tensor = torch.from_numpy(chunk.copy())
                    with torch.no_grad():
                        voice_prob = self._vad_model(tensor, self.sample_rate).item()

                    is_voice = voice_prob >= self.vad_threshold

                    if not is_speaking:
                        # Fase menunggu: simpan ke ring buffer
                        ring_buffer.append(chunk.copy())

                        if is_voice:
                            # Suara terdeteksi: masuk fase rekaman
                            is_speaking = True
                            silence_start = None

                            # Flush ring buffer (agar suku kata pertama tidak hilang)
                            audio_buffer.extend(list(ring_buffer))
                            audio_buffer.append(chunk.copy())

                            if not speech_started:
                                speech_started = True
                                logger.debug(f"VAD aktif (p={voice_prob:.2f}), mulai rekam.")
                                if on_speech_start is not None:
                                    try:
                                        on_speech_start()
                                    except Exception as cb_err:
                                        logger.warning(f"on_speech_start callback error: {cb_err}")
                    else:
                        # Fase rekaman aktif
                        audio_buffer.append(chunk.copy())

                        if not is_voice:
                            # Suara berhenti: mulai hitung silence timeout
                            if silence_start is None:
                                silence_start = time.perf_counter()
                            elif time.perf_counter() - silence_start >= self.silence_timeout:
                                # Diam cukup lama → akhiri rekaman
                                logger.debug(
                                    f"Diam >{self.silence_timeout}s, rekaman selesai. "
                                    f"Buffer: {len(audio_buffer)} chunks "
                                    f"({len(audio_buffer)*self.chunk_size/self.sample_rate:.2f}s)"
                                )
                                break
                        else:
                            # Masih bicara: reset timer keheningan
                            silence_start = None

        except KeyboardInterrupt:
            logger.info("listen() dihentikan oleh pengguna (Ctrl+C).")
            return ""
        except Exception as e:
            logger.error(f"Error di stream audio: {e}")
            raise

        if not audio_buffer:
            logger.warning("Tidak ada audio yang terekam.")
            return ""

        # Gabungkan semua chunk menjadi satu array float32
        full_audio = np.concatenate(audio_buffer, axis=0)
        logger.info(
            f"Merekam {len(full_audio)/self.sample_rate:.2f}s audio, "
            f"mengirim ke Whisper..."
        )

        text, elapsed = self.transcribe(full_audio, language=language, beam_size=beam_size)

        if text:
            logger.success(f"Transkripsi ({elapsed*1000:.0f}ms): \"{text}\"")
        else:
            logger.warning("Whisper menghasilkan teks kosong.")

        return text

    # ------------------------------------------------------------------
    # Listen loop: dengarkan berulang-ulang (generator)
    # ------------------------------------------------------------------

    def listen_loop(
        self,
        language: str = "id",
        beam_size: int = 1,
        stop_event: Optional[threading.Event] = None,
        on_speech_start: Optional[callable] = None,
    ):
        """
        Generator yang memanggil listen() berulang-ulang.
        Yield teks transkripsi setiap kali pengguna selesai bicara.

        Gunakan stop_event.set() dari thread lain untuk menghentikan loop.

        Contoh:
            stop = threading.Event()
            for text in ear.listen_loop(stop_event=stop):
                print(f"User: {text}")
                if text == "selesai":
                    stop.set()
        """
        logger.info("Memulai listen loop. Tekan Ctrl+C atau set stop_event untuk berhenti.")
        while True:
            if stop_event is not None and stop_event.is_set():
                break
            text = self.listen(
                language=language,
                beam_size=beam_size,
                stop_event=stop_event,
                on_speech_start=on_speech_start,
            )
            if text:
                yield text
            if stop_event is not None and stop_event.is_set():
                break

    # ------------------------------------------------------------------
    # Dunder
    # ------------------------------------------------------------------

    def __repr__(self) -> str:
        status = "loaded" if self._loaded else "not loaded"
        return (
            f"LocalEar(model={self.model_size!r}, device={self.device!r}, "
            f"compute_type={self.compute_type!r}, status={status!r})"
        )
