"""
main.py — Entry Point: Jian 2D VTuber AI Assistant (Tahap 6: Orkestrasi Penuh)
==============================================================================
Menyatukan seluruh modul pipeline lokal (Hybrid CPU + GPU) dalam arsitektur
thread-safe + asyncio:

  [Mic / VAD + Whisper STT]            core/stt.py    (LocalEar)
    -> [LLM Ollama + Sliding Window]   core/llm.py    (CharacterBrain, streaming)
    -> [Parser Tag Emosi]              core/llm.py    (StreamingSegmentParser)
    -> [Pipeline Kalimat Piper+RVC]    core/voice.py  (AnimeVoicePipeline)
    -> [Audio Playback + RMS Lip-Sync + Subtitle]  core/avatar.py + ui/app_window.py

Arsitektur threading:
  * MAIN THREAD    : UI pywebview (`DesktopAppWindow`, wajib di Windows agar
                     WebView2 tidak freeze). Membuat `AvatarController`,
                     jembatan API `JsApiBridge`, jendela transparan; menunggu
                     sinyal `on_avatar_ready` (`controller.wait_until_ready()`)
                     sebelum memulai loop percakapan; status HUD
                     `Memuat model...` -> `Siap`.
  * BACKGROUND     : event loop `asyncio` pada DAEMON THREAD terpisah
                     (`vtuber-orchestrator`) untuk siklus percakapan penuh.
  * SENTENCE-LEVEL STREAMING: respons LLM dipecah per kalimat/klausa
                     (`. ! ? ~ \\n`); kalimat pertama langsung disintesis
                     Piper + RVC & diputar tanpa menunggu seluruh paragraf.
  * INTERUPSI (barge-in) `interrupt_event` (threading.Event):
      - Tombol HUD `Stop Suara` (`stop_speaking`) -> `interrupt_event.set()`
      - Voice Barge-In (opsional `.env ENABLE_VOICE_BARGE_IN`): saat status
        `Bicara...` & mic aktif, VAD/energi suara user melewati ambang ->
        `interrupt_event.set()` -> potong ucapan & langsung mendengarkan.
      - Efek pembersihan: hentikan token LLM, kosongkan antrean kalimat
        TTS/RVC, `sd.stop()`, `setMouthOpen(0.0)`, emosi `netral`, HUD `Siap`.
  * `toggle_mute()`: hentikan pembacaan mic untuk STT + perbarui status
        `Mic Muted` / `Siap` di `AvatarController`.

Sliding window percakapan: `CharacterBrain` (`core/llm.py`) menyimpan system
prompt persona Jian permanen di indeks ke-0 + `collections.deque(maxlen=
MAX_HISTORY_TURNS * 2)` (default 10 pasang, `.env`-configurable).

Jalankan:
    python main.py
    python main.py --text-only      # mode ketik terminal (tanpa mikrofon)
    python main.py --debug
"""

from __future__ import annotations

import argparse
import asyncio
import os
import queue
import sys
import threading
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from loguru import logger

# ---------------------------------------------------------------------------
# Base dir dinamis (script & `.exe` frozen) — core/paths.py
# ---------------------------------------------------------------------------
from core.paths import get_base_dir, get_env_path

PROJECT_ROOT: Path = get_base_dir()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

load_dotenv(dotenv_path=get_env_path(), override=False)

from core.avatar import AvatarController  # noqa: E402
from core.llm import (  # noqa: E402
    VALID_EMOTIONS,
    CharacterBrain,
    SpeechSegment,
    VTuberResponse,
    extract_emotion,
    normalize_emotion,
    sanitize_for_tts,
    split_sentences,
    strip_emotion_tags,
)
from core.stt import LocalEar  # noqa: E402
from core.voice import AnimeVoicePipeline  # noqa: E402
from ui.app_window import DesktopAppWindow, JsApiBridge  # noqa: E402

# ---------------------------------------------------------------------------
# Konstanta status Mini-HUD (sinkronisasi konsisten)
# ---------------------------------------------------------------------------
STATUS_LOADING = "Memuat model..."
STATUS_READY = "Siap"
STATUS_LISTENING = "Mendengarkan..."
STATUS_THINKING = "Berpikir..."
STATUS_SPEAKING = "Bicara..."
STATUS_MUTED = "Mic Muted"

NEUTRAL_EMOTION = "netral"

# ---------------------------------------------------------------------------
# Helpers konfigurasi .env
# ---------------------------------------------------------------------------

def _env_bool(key: str, default: bool) -> bool:
    raw = os.environ.get(key)
    if raw is None:
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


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


def _env_str_os(key: str, default: str) -> str:
    raw = os.environ.get(key)
    if raw is None or raw.strip() == "":
        return default
    return raw.strip()


def check_python_version() -> None:
    """Verifikasi versi Python minimal yang dibutuhkan."""
    major, minor = sys.version_info.major, sys.version_info.minor
    if (major, minor) < (3, 13):
        print(f"[ERROR] Python 3.13+ diperlukan. Versi aktif: {sys.version}")
        sys.exit(1)


# ---------------------------------------------------------------------------
# Voice Barge-In monitor (opsional, .env ENABLE_VOICE_BARGE_IN)
# ---------------------------------------------------------------------------

class BargeInMonitor:
    """
    Thread daemon ringan yang memantau mikrofon SAAT avatar berstatus `Bicara...`
    untuk memicu interupsi (`interrupt_event.set()`).

    Aktif hanya bila `ENABLE_VOICE_BARGE_IN=true` di .env, mic tidak di-mute,
    dan `LocalEar` sudah dimuat. Mendeteksi suara user melewati ambang energi
    (`BARGE_IN_ENERGY_THRESHOLD`, RMS) dan/atau probabilitas VAD Silero
    (`BARGE_IN_VAD_THRESHOLD`). Gagal membuka mic -> monitor dinonaktifkan
    diam-diam (tidak merusak pipeline).
    """

    def __init__(
        self,
        ear: Optional[LocalEar],
        interrupt_event: threading.Event,
        is_speaking: callable,
        is_muted: callable,
        *,
        energy_threshold: float = 0.02,
        vad_threshold: float = 0.6,
        cooldown_sec: float = 0.35,
    ) -> None:
        self._ear = ear
        self._interrupt = interrupt_event
        self._is_speaking = is_speaking
        self._is_muted = is_muted
        self.energy_threshold = float(energy_threshold)
        self.vad_threshold = float(vad_threshold)
        self.cooldown_sec = float(cooldown_sec)
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="vtuber-barge-in", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    def _run(self) -> None:
        try:
            import numpy as np
            import sounddevice as sd
        except Exception as e:  # pragma: no cover
            logger.debug(f"BargeInMonitor nonaktif (import): {e}")
            return

        sample_rate = self._ear.sample_rate if self._ear is not None else 16000
        chunk_size = self._ear.chunk_size if self._ear is not None else 512
        mic_device = self._ear.mic_device_index if self._ear is not None else None
        last_trigger = 0.0

        try:
            with sd.InputStream(
                samplerate=sample_rate,
                channels=1,
                dtype="float32",
                blocksize=chunk_size,
                device=mic_device,
            ) as stream:
                while not self._stop.is_set():
                    # Hanya aktif saat benar-benar berbicara & mic tidak muted
                    if not self._is_speaking() or self._is_muted():
                        self._stop.wait(0.05)
                        continue

                    raw, _ov = stream.read(chunk_size)
                    chunk = raw[:, 0] if raw.ndim == 2 else raw
                    chunk = np.asarray(chunk, dtype=np.float32)
                    if chunk.size == 0:
                        continue

                    # Ambang energi (RMS)
                    rms = float(np.sqrt(np.mean(np.square(chunk))))
                    energy_hit = rms >= self.energy_threshold

                    # Ambang VAD Silero (jika model tersedia)
                    vad_hit = False
                    if self._ear is not None and getattr(self._ear, "_loaded", False):
                        try:
                            prob = self._ear.detect_voice_activity(chunk.copy())
                            vad_hit = prob >= self.vad_threshold
                        except Exception:
                            vad_hit = False

                    if (energy_hit or vad_hit) and not self._is_muted():
                        import time as _t
                        now = _t.perf_counter()
                        if now - last_trigger >= self.cooldown_sec:
                            last_trigger = now
                            logger.info(
                                f"Voice barge-in terdeteksi (rms={rms:.4f}, "
                                f"vad={'hit' if vad_hit else '-'}) -> interupsi."
                            )
                            self._interrupt.set()
        except Exception as e:  # pragma: no cover - tanpa perangkat audio
            logger.debug(f"BargeInMonitor berhenti (mic tidak tersedia): {e}")
            return


# ---------------------------------------------------------------------------
# VTuberAssistant — Orkestrator Utama
# ---------------------------------------------------------------------------

class VTuberAssistant:
    """Orkestrator thread-safe yang mengikat STT, LLM, TTS, Avatar, dan Desktop UI."""

    def __init__(self, text_only: bool = False) -> None:
        self.text_only = bool(text_only)

        # ---- Komponen inti (inisialisasi di main thread) ----
        self.avatar = AvatarController()
        self.brain = CharacterBrain()
        self.voice = AnimeVoicePipeline()
        self.ear: Optional[LocalEar] = None if text_only else LocalEar()

        # ---- Konfigurasi ----
        self.max_history_turns = self.brain.max_history_turns
        self.stt_language = _env_str_os("STT_LANGUAGE", "id")
        # Voice barge-in opsional (.env)
        self.enable_voice_barge_in = _env_bool("ENABLE_VOICE_BARGE_IN", False) or _env_bool("BARGE_IN", False)
        self.barge_in_energy_threshold = _env_float("BARGE_IN_ENERGY_THRESHOLD", 0.02)
        self.barge_in_vad_threshold = _env_float("BARGE_IN_VAD_THRESHOLD", 0.6)

        # ---- Sinkronisasi thread ----
        self._app_stop_event = threading.Event()       # tutup aplikasi
        self._listen_stop_event = threading.Event()    # hentikan rekaman STT
        self._muted_event = threading.Event()          # Mic Muted
        self.interrupt_event = threading.Event()       # interupsi (barge-in / stop_speaking)

        # antrean kalimat TTS/RVC yang belum diputar (dikosongkan saat interupsi)
        self._sentence_queue: Optional[queue.Queue] = None
        self._producer_task: Optional[asyncio.Task] = None
        self._consumer_task: Optional[asyncio.Task] = None
        self._loop: Optional[asyncio.AbstractEventLoop] = None

        # status bicara untuk barge-in
        self._speaking_flag = threading.Event()

        # ---- Tahap 7: Push-to-Talk + Vision + Tray/Hotkeys ----
        self.ptt_mode = _env_bool("PTT_MODE", False)
        self._ptt_active = threading.Event()
        self.enable_vision = _env_bool("ENABLE_VISION", False) or bool(getattr(self.brain, "enable_vision", False))

        self._tray = None
        self._hotkeys = None

        self._piper_available = False
        self._warned_no_piper = False
        self._loop_thread: Optional[threading.Thread] = None

        # ---- Jembatan API JS + jendela transparan (main thread) ----
        self.window = DesktopAppWindow(
            avatar=self.avatar,
            on_toggle_mute=self.toggle_mute,
            on_stop_speaking=self.stop_speaking,
            on_close=self._handle_close,
            title="Jian — 2D VTuber AI Assistant",
        )
        # Alias kompatibel: `JsApiBridge`
        self.js_api_bridge: JsApiBridge = self.window.api

        # Voice barge-in monitor (opsional)
        self._barge_in: Optional[BargeInMonitor] = None
        if self.enable_voice_barge_in and self.ear is not None:
            self._barge_in = BargeInMonitor(
                ear=self.ear,
                interrupt_event=self.interrupt_event,
                is_speaking=self._speaking_flag.is_set,
                is_muted=self._muted_event.is_set,
                energy_threshold=self.barge_in_energy_threshold,
                vad_threshold=self.barge_in_vad_threshold,
            )

    # ------------------------------------------------------------------
    # Status HUD helper
    # ------------------------------------------------------------------

    def set_status(self, status: str) -> None:
        """Perbarui indikator status Mini-HUD secara konsisten."""
        self.avatar.set_status(status)

    def _status_after_idle(self) -> str:
        return STATUS_MUTED if self._muted_event.is_set() else STATUS_READY

    # ------------------------------------------------------------------
    # Kontrol Mini-HUD (JsApiBridge callbacks)
    # ------------------------------------------------------------------

    def toggle_mute(self, muted: Optional[bool] = None) -> bool:
        """
        Sinkronisasi `toggle_mute()` (tombol `Mic Aktif` / `Mic Muted`, tray, hotkey `Alt+M`):

        - `muted=None` -> toggle dari state saat ini,
        - saat di-mute: SEGERA hentikan pembacaan audio mikrofon untuk STT
          (`_listen_stop_event.set()` + `_muted_event.set()`),
        - perbarui status di `AvatarController` (`Mic Muted` / `Siap`),
        - sinkronkan tampilan tombol (`set_muted_ui`) + `JsApi.is_muted`.
        Kembalikan status muted akhir.
        """
        if muted is None:
            muted = not self._muted_event.is_set()
        muted = bool(muted)
        self._apply_mute(muted)
        return muted

    def _apply_mute(self, muted: bool) -> None:
        if muted:
            self._muted_event.set()
            self._listen_stop_event.set()     # putus pembacaan mic untuk STT
            logger.info("Mikrofon di-mute (toggle_mute).")
        else:
            self._muted_event.clear()
            self._listen_stop_event.clear()
            logger.info("Mikrofon diaktifkan (toggle_mute).")

        try:
            self.avatar.set_muted_ui(muted)
        except Exception as e:
            logger.debug(f"set_muted_ui warning: {e}")

        # sinkronkan JsApi.is_muted
        try:
            api = getattr(self.window, "api", None)
            if api is not None:
                api.is_muted = muted
        except Exception:
            pass

        self.avatar.set_status(STATUS_MUTED if muted else STATUS_READY)

    @property
    def is_muted(self) -> bool:
        return self._muted_event.is_set()

    # ------------------------------------------------------------------
    # Tahap 7: Push-to-Talk
    # ------------------------------------------------------------------

    def _handle_ptt(self, active: bool) -> None:
        """Push-to-Talk: aktifkan rekaman selama hotkey ditekan; hentikan saat dilepas."""
        if active:
            self._ptt_active.set()
            self._listen_stop_event.clear()
            logger.debug("Push-to-Talk: active.")
        else:
            self._ptt_clear()
            logger.debug("Push-to-Talk: release.")

    def _ptt_clear(self) -> None:
        self._ptt_active.clear()
        self._listen_stop_event.set()   # potong rekaman saat dilepas

    def stop_speaking(self) -> None:
        """
        Interupsi seketika (`interrupt_event.set()`) — pemicu #1: tombol HUD `Stop Suara`.

        Efek pembersihan:
          - hentikan aliran token LLM yang sedang berjalan (cancel producer),
          - kosongkan antrean kalimat TTS/RVC yang belum diputar,
          - hentikan playback `sounddevice` seketika (`sd.stop()`),
          - reset mulut `setMouthOpen(0.0)`, ekspresi `netral`, HUD `Siap`.
        """
        logger.info("stop_speaking() -> interupsi respons.")

        # 1) Sinyal interupsi
        self.interrupt_event.set()

        # 2) Hentikan aliran token LLM + producer/consumer task
        self._cancel_producer()

        # 3) Kosongkan antrean kalimat TTS/RVC
        self._drain_sentence_queue()

        # 4) Hentikan playback audio seketika
        try:
            self.voice.stop()
        except Exception as e:
            logger.debug(f"voice.stop() warning: {e}")

        self._speaking_flag.clear()

        # 5) Reset avatar + HUD
        self.avatar.set_mouth_open(0.0)
        self.avatar.set_emotion(NEUTRAL_EMOTION)
        self.avatar.set_status(self._status_after_idle())

    # ------------------------------------------------------------------
    # Kontrol internal aplikasi
    # ------------------------------------------------------------------

    def _handle_close(self) -> None:
        logger.info("Menutup Jian VTuber Assistant...")
        self._app_stop_event.set()
        self._listen_stop_event.set()
        self.interrupt_event.set()
        self.stop_speaking()
        if self._barge_in is not None:
            self._barge_in.stop()

    def _handle_toggle_mute(self, muted: bool) -> None:  # kompatibel penamaan lama
        self.toggle_mute(muted)

    def _handle_stop_speaking(self) -> None:  # kompatibel penamaan lama
        self.stop_speaking()

    # ------------------------------------------------------------------
    # Tahap 7: visibility, reset bounds, clean shutdown
    # ------------------------------------------------------------------

    def toggle_visibility(self) -> bool:
        """Tampilkan / Sembunyikan avatar (tray & hotkey `Alt+H`)."""
        return self.window.toggle_visibility()

    def reset_window_bounds(self) -> None:
        """Reset posisi (kanan bawah) & skala jendela ke default."""
        self.window.reset_window_bounds()

    def _start_accessories(self) -> None:
        """Tahap 7: system tray + global hotkeys."""
        try:
            from ui.tray import SystemTray

            self._tray = SystemTray(self, title="Jian")
            self._tray.start()
        except Exception as e:
            logger.warning(f"System tray gagal dimulai: {e}")
            self._tray = None

        try:
            from ui.hotkeys import HotkeyManager

            self._hotkeys = HotkeyManager(
                on_toggle_mute=lambda: self.toggle_mute(),
                on_stop_speaking=self.stop_speaking,
                on_toggle_window=self.toggle_visibility,
                on_ptt=self._handle_ptt,
                hotkey_toggle_mute=_env_str_os("HOTKEY_TOGGLE_MUTE", "alt+m"),
                hotkey_stop_speaking=_env_str_os("HOTKEY_STOP_SPEAKING", "alt+s"),
                hotkey_toggle_window=_env_str_os("HOTKEY_TOGGLE_WINDOW", "alt+h"),
                ptt_mode=self.ptt_mode,
                ptt_hotkey=_env_str_os("PTT_HOTKEY", "alt+space"),

            )
            self._hotkeys.start()
        except Exception as e:
            logger.warning(f"Global hotkeys gagal dimulai: {e}")
            self._hotkeys = None

    def _stop_accessories(self) -> None:
        if self._hotkeys is not None:
            try:
                self._hotkeys.stop()
            except Exception:
                pass
            self._hotkeys = None
        if self._tray is not None:
            try:
                self._tray.stop()
            except Exception:
                pass
            self._tray = None

    def close_app(self) -> None:
        """
        Keluar aplikasi bersih: pembersihan thread, audio stream, tray icon,
        hotkeys, cursor tracker, server statis, dan jendela.
        """
        logger.info("close_app() — keluar aplikasi.")
        self._handle_close()
        self._stop_accessories()
        # hentikan audio
        try:
            self.voice.stop()
        except Exception:
            pass
        # tutup jendela
        try:
            self.window.close()
        except Exception as e:
            logger.debug(f"window.close() warning: {e}")

    # ------------------------------------------------------------------
    # Interupsi helpers
    # ------------------------------------------------------------------

    def _cancel_producer(self) -> None:
        """Batalkan producer (aliran token LLM) & consumer task secara thread-safe."""
        loop = self._loop
        if loop is None:
            return
        for task in (self._producer_task, self._consumer_task):
            if task is not None and not task.done():
                try:
                    loop.call_soon_threadsafe(task.cancel)
                except RuntimeError:
                    pass

    def _drain_sentence_queue(self) -> None:
        q = self._sentence_queue
        if q is None:
            return
        try:
            while True:
                q.get_nowait()
        except queue.Empty:
            pass

    # ------------------------------------------------------------------
    # Startup & inisialisasi pipeline
    # ------------------------------------------------------------------

    async def _initialize_components(self) -> bool:
        """Muat model Voice, STT, dan cek koneksi Ollama."""
        self.avatar.set_status(STATUS_LOADING)
        self.avatar.set_emotion("pikir")
        self.avatar.show_subtitle("Jian", "Bentar ya, aku lagi nyiapin suara dan telingaku dulu...")

        # 1. Voice Pipeline (GPT-SoVITS / VOICEVOX / Piper + RVC ONNX)
        try:
            await asyncio.to_thread(self.voice.load)
            self._piper_available = self.voice.is_ready
            if not self._piper_available:
                logger.warning(
                    "Backend TTS belum siap atau aset Piper belum ditemukan; berjalan dalam mode subtitle saja."
                )
        except Exception as e:
            logger.error(f"Gagal inisialisasi VoicePipeline: {e}")
            self._piper_available = False

        # 2. STT (Silero VAD + Faster-Whisper CPU)
        if not self.text_only and self.ear is not None:
            try:
                self.avatar.set_status("Memuat STT...")
                await asyncio.to_thread(self.ear.load)
            except Exception as e:
                logger.error(f"Gagal memuat STT (LocalEar): {e}")
                self.avatar.set_emotion("kaget")
                self.avatar.set_status("Error STT")
                self.avatar.show_subtitle(
                    "Jian", "Aduh, modul telinga STT gagal dimuat. Cek log terminal ya!"
                )
                return False

        # 3. Ollama LLM check
        ollama_ok = await self.brain.ping()
        if ollama_ok:
            logger.success(f"Ollama terhubung di {self.brain.base_url} (model={self.brain.model})")
        else:
            logger.warning(
                f"Ollama belum merespons di {self.brain.base_url}. "
                "Respons fallback akan digunakan sampai Ollama aktif."
            )

        self.avatar.set_emotion("sapa")
        self.avatar.set_status(STATUS_READY)
        self.avatar.show_subtitle("Jian", "Halo! Aku Jian, siap nemenin kamu ngobrol hari ini~")
        return True

    # ------------------------------------------------------------------
    # Sentence-Level Streaming pipeline untuk satu giliran
    # ------------------------------------------------------------------

    async def _process_user_turn(self, user_text: str) -> None:
        """Jalankan siklus penuh untuk satu input user (streaming kalimat + interupsi)."""
        # Reset sinyal interupsi untuk giliran baru
        self.interrupt_event.clear()
        self._speaking_flag.clear()

        logger.info(f"User: {user_text}")
        self.avatar.show_subtitle("Kamu", user_text)
        self.avatar.set_status(STATUS_THINKING)
        self.avatar.set_emotion("pikir")

        # Tahap 7: On-Demand Screen Awareness (Vision) — tangkap layar bila diminta
        images = self._maybe_capture_screen(user_text)

        # antrean kalimat thread-safe
        sentence_queue: queue.Queue = queue.Queue()
        self._sentence_queue = sentence_queue
        producer_done = threading.Event()

        async def producer() -> None:
            """LLM streaming -> parser emosi -> pecah kalimat -> antrean."""
            try:
                if images:
                    stream = self.brain.chat_stream(user_text, language="ja", images=images)
                else:
                    stream = self.brain.chat_stream(user_text, language="ja")
                async for seg in stream:
                    if self.interrupt_event.is_set() or self._app_stop_event.is_set():
                        break
                    text = sanitize_for_tts(strip_emotion_tags(seg.teks))
                    if not text:
                        continue
                    emotion = normalize_emotion(seg.emosi)
                    sentence_queue.put(SpeechSegment(emosi=emotion, teks=text))
                    await asyncio.sleep(0)  # kasih consumer slot
            except asyncio.CancelledError:
                logger.info("Producer LLM dibatalkan (interupsi).")
                raise
            except Exception as e:
                logger.error(f"Error producer LLM stream: {e}")
            finally:
                producer_done.set()
                sentence_queue.put(None)  # sentinel

        async def consumer() -> None:
            """Ambil kalimat -> Piper + RVC -> playback + RMS lip-sync + subtitle + emosi."""
            while True:
                if self.interrupt_event.is_set() or self._app_stop_event.is_set():
                    break
                try:
                    seg = sentence_queue.get_nowait()
                except queue.Empty:
                    if producer_done.is_set() and sentence_queue.empty():
                        break
                    await asyncio.sleep(0.01)
                    continue

                if seg is None:
                    break
                if self.interrupt_event.is_set() or self._app_stop_event.is_set():
                    break

                await self._speak_segment(seg, sentence_queue)

            self._speaking_flag.clear()
            self.avatar.set_mouth_open(0.0)

        producer_task = asyncio.create_task(producer())
        consumer_task = asyncio.create_task(consumer())
        self._producer_task = producer_task
        self._consumer_task = consumer_task

        # Voice barge-in: pantau mic saat berbicara
        if self._barge_in is not None:
            self._barge_in.start()

        try:
            await asyncio.gather(producer_task, consumer_task, return_exceptions=True)
        finally:
            if self._barge_in is not None:
                self._barge_in.stop()
            self._producer_task = None
            self._consumer_task = None
            self._sentence_queue = None
            self._speaking_flag.clear()
            self.avatar.set_mouth_open(0.0)

        # Status setelah selesai / diinterupsi
        if self.interrupt_event.is_set():
            self.avatar.set_emotion(NEUTRAL_EMOTION)
        if not self._app_stop_event.is_set():
            self.avatar.set_status(self._status_after_idle())

    def _maybe_capture_screen(self, user_text: str) -> Optional[list[str]]:
        """Tahap 7: tangkap layar base64 bila vision aktif + frasa pemicu; None bila tidak."""
        if not getattr(self, "enable_vision", False):
            return None
        try:
            from core.vision import capture_screen_base64, is_vision_request

            if not is_vision_request(user_text):
                return None
            img = capture_screen_base64(max_width=1024, quality=85)
            if not img:
                logger.warning("Vision: tangkapan layar gagal; lanjut tanpa gambar.")
                return None
            return [img]
        except Exception as e:
            logger.warning(f"Vision capture error: {e}; lanjut tanpa gambar.")
            return None

    async def _speak_segment(self, seg: SpeechSegment, sentence_queue: queue.Queue) -> None:
        """Sintesis (Piper + RVC) + playback + subtitle + emosi + RMS lip-sync satu kalimat."""
        if self.interrupt_event.is_set() or self._app_stop_event.is_set():
            return

        # Emosi + subtitle SEGERA, sebelum suara selesai (clean tanpa tag)
        clean_text = sanitize_for_tts(strip_emotion_tags(seg.teks))
        emotion = normalize_emotion(seg.emosi)
        if emotion not in VALID_EMOTIONS:
            emotion = NEUTRAL_EMOTION
        self.avatar.set_emotion(emotion)
        self.avatar.show_subtitle("Jian", clean_text)

        # Status bicara
        if not self.interrupt_event.is_set():
            self.avatar.set_status(STATUS_SPEAKING)

        if not clean_text:
            return

        if not self._piper_available:
            # Mode tanpa audio: jeda baca singkat agar ekspresi tetap terlihat
            if not self._warned_no_piper:
                logger.info("Mode tanpa audio: backend TTS belum siap.")
                self._warned_no_piper = True
            read_sec = min(3.0, max(0.4, len(clean_text) * 0.045))
            self._speaking_flag.set()
            try:
                waited = 0.0
                # potong jeda seketika bila diinterupsi (<300 ms)
                while waited < read_sec:
                    if self.interrupt_event.is_set() or self._app_stop_event.is_set():
                        return
                    step = min(0.05, read_sec - waited)
                    await asyncio.sleep(step)
                    waited += step
            finally:
                self._speaking_flag.clear()
            return

        try:
            # Stage Piper + RVC (blocking CPU/GPU -> thread)
            audio, sr, _metrics = await asyncio.to_thread(self.voice.synthesize, clean_text)
            if self.interrupt_event.is_set() or self._app_stop_event.is_set():
                return
            if audio is None or len(audio) == 0:
                return

            self._speaking_flag.set()

            # Playback streaming + RMS lip-sync real-time (blocking -> thread)
            await asyncio.to_thread(
                self.voice.play_audio,
                audio,
                sr,
                self.avatar.set_mouth_from_rms,   # sinyal amplitudo RMS -> setMouthOpen
            )
        except asyncio.CancelledError:
            self.voice.stop()
            raise
        except Exception as e:
            logger.error(f"Error TTS/playback kalimat: {e}")
        finally:
            self._speaking_flag.clear()
            self.avatar.set_mouth_open(0.0)

    # ------------------------------------------------------------------
    # Input user (VAD + Whisper STT atau terminal)
    # ------------------------------------------------------------------

    async def _get_user_input(self) -> str:
        """Ambil satu input ucapan dari mikrofon atau ketikan terminal."""
        if self.text_only or self.ear is None:
            self.avatar.set_status("Menunggu ketikan...")
            try:
                text = await asyncio.to_thread(input, "\nKamu > ")
                return text.strip()
            except EOFError:
                self._app_stop_event.set()
                return ""

        # Tunggu selama mic sedang di-mute
        while self._muted_event.is_set() and not self._app_stop_event.is_set():
            self.avatar.set_status(STATUS_MUTED)
            await asyncio.sleep(0.15)

        # Tahap 7 Push-to-Talk: hanya rekam selama hotkey ditekan/diaktifkan
        if self.ptt_mode:
            while not self._ptt_active.is_set() and not self._app_stop_event.is_set():
                self.avatar.set_status(STATUS_MUTED)
                await asyncio.sleep(0.1)

        if self._app_stop_event.is_set():
            return ""

        self._listen_stop_event.clear()
        self.avatar.set_status(STATUS_LISTENING)

        def _on_speech_start() -> None:
            self.avatar.set_status("Merekam suara...")

        stt_lang = _env_str_os("STT_LANGUAGE", "id")
        try:
            text = await asyncio.to_thread(
                self.ear.listen,
                stt_lang,
                1,
                self._listen_stop_event,   # stop_event
                _on_speech_start,          # on_speech_start
            )
            return text.strip()
        except Exception as e:
            logger.error(f"Error STT listen(): {e}")
            await asyncio.sleep(0.5)
            return ""

    # ------------------------------------------------------------------
    # Main async orchestrator loop (background daemon thread)
    # ------------------------------------------------------------------

    async def _async_loop(self) -> None:
        self._loop = asyncio.get_running_loop()

        # Main thread sudah menunggu ready; tetap aman jika dipanggil langsung.
        if not self.avatar.wait_until_ready(timeout=15.0):
            logger.error("Timeout menunggu jendela PyWebView siap.")
            return

        ok = await self._initialize_components()
        if not ok:
            return

        logger.info(
            f"Loop percakapan Jian aktif. Sliding window: "
            f"maxlen={self.brain.max_history} (MAX_HISTORY_TURNS={self.max_history_turns}), "
            f"system prompt permanen di indeks 0."
        )

        try:
            while not self._app_stop_event.is_set():
                user_text = await self._get_user_input()
                if self._app_stop_event.is_set():
                    break
                if not user_text:
                    continue

                if self.text_only and user_text.lower() in ("keluar", "exit", "quit"):
                    self.window.close()
                    break

                await self._process_user_turn(user_text)
        finally:
            await self.brain.close()
            try:
                self.voice.stop()
            except Exception:
                pass
            logger.info("Loop percakapan selesai.")

    def _background_entry(self) -> None:
        """Jalankan event loop asyncio pipeline di background daemon thread."""
        try:
            asyncio.run(self._async_loop())
        except Exception as e:
            logger.exception(f"Unhandled error di pipeline loop: {e}")

    # ------------------------------------------------------------------
    # Entry: main thread UI + background daemon thread
    # ------------------------------------------------------------------

    def start_orchestrator(self) -> None:
        """Mulai background asyncio daemon thread untuk siklus percakapan."""
        self._loop_thread = threading.Thread(
            target=self._background_entry,
            name="vtuber-orchestrator",
            daemon=True,
        )
        self._loop_thread.start()

    def run(self, debug: bool = False) -> None:
        """
        MAIN THREAD (wajib di Windows agar WebView2 tidak freeze):

          1. Buat jendela transparan + `JsApiBridge` (sudah di __init__; `create` di sini).
          2. Status HUD `Memuat model...`.
          3. Tunggu sinyal `on_avatar_ready` -> `controller.wait_until_ready()`.
          4. HUD `Siap`.
          5. Mulai background asyncio daemon thread (`start_orchestrator`).
          6. Jalankan GUI event loop pywebview di main thread.

        `DesktopAppWindow.run(on_ready=...)` juga bisa dipakai; di sini kita
        mengontrol urutan eksplisit: `create()` -> `wait_until_ready()` ->
        `start_orchestrator()` -> `webview.start()`.
        """
        import webview  # noqa: WPS433 (import lokal: hanya diperlukan di runtime GUI)

        # 1) Buat jendela (tanpa auto-start on_ready; kita kontrol urutan sendiri)
        self.window.create(on_ready=None)

        # 2) Status awal Mini-HUD
        self.avatar.set_status(STATUS_LOADING)
        self.avatar.show_subtitle("Jian", "Memuat model...")

        try:
            # 3) GUI loop harus berjalan agar halaman siap; pywebview `start`
            #    dipanggil di main thread, tapi readiness ditangani background.
            #    Kita pakai callback `events.loaded`? `create()` sudah pasang.
            #    Sederhana: mulai GUI lalu start orchestrator setelah ready di bg.
            #    Tapi kita ingin main thread menunggu ready SEBELUM memulai loop...
            #    -> Gunakan pywebview `start(func=...)` agar GUI sudah jalan.
            def _bootstrap() -> None:
                # dipanggil pywebview di thread sendiri SETELAH GUI mulai
                ready = self.avatar.wait_until_ready(timeout=20.0)
                if ready:
                    self.avatar.set_status(STATUS_READY)
                else:
                    logger.warning("on_avatar_ready tidak diterima dalam 20s; lanjut tanpa siap.")
                    self.avatar.set_status(STATUS_READY)
                # background asyncio daemon thread
                self.start_orchestrator()

                # Tahap 7: system tray + global hotkeys (+PTT)
                self._start_accessories()

            webview.start(func=_bootstrap, debug=debug)
        finally:
            self._handle_close()
            self._stop_accessories()
            self.avatar.mark_closed()
            self.window._stop_static_server()  # noqa: SLF001 (bersihkan server statis)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Jian — 2D VTuber AI Assistant")
    parser.add_argument(
        "--text-only",
        action="store_true",
        help="Gunakan input ketikan terminal alih-alih mikrofon (tanpa STT).",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Aktifkan DevTools PyWebView dan log level DEBUG.",
    )
    return parser.parse_args()


def main() -> None:
    check_python_version()
    args = parse_args()

    logger.remove()
    logger.add(
        sys.stderr,
        format="<green>{time:HH:mm:ss}</green> | <level>{level:<8}</level> | {message}",
        level="DEBUG" if args.debug else "INFO",
        colorize=True,
    )

    logger.info(f"Memulai Jian — 2D VTuber AI Assistant... (base={PROJECT_ROOT})")
    assistant = VTuberAssistant(text_only=args.text_only)
    try:
        assistant.run(debug=args.debug)
    except KeyboardInterrupt:
        assistant._handle_close()


if __name__ == "__main__":
    main()
