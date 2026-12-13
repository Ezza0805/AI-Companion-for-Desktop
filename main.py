"""
main.py — Entry Point: Jane Doe 2D VTuber AI Assistant (Tahap 6: Orkestrasi Penuh)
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
prompt persona Jane Doe permanen di indeks ke-0 + `collections.deque(maxlen=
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
import re
import sys
import threading
from pathlib import Path
from typing import Optional

import httpx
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
from core.character_profiles import (  # noqa: E402
    get_profile,
    list_public_profiles,
    load_character_profiles,
)
from core.llm import (  # noqa: E402
    BILINGUAL_SEPARATOR,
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
# Terjemahan Subtitle (Bahasa Jepang -> Bahasa Indonesia santai)
# ---------------------------------------------------------------------------
# Berjalan SECARA PARALEL dengan sintesis suara GPT-SoVITS tanpa menambah
# jeda suara (latency): permintaan terjemahan TIDAK pernah memblokir
# `voice.synthesize()` / `voice.play_audio()`.
SUBTITLE_TRANSLATOR_OLLAMA = "ollama"
DEFAULT_CHARACTER_NAME = "Jane"
DEFAULT_OLLAMA_TRANSLATOR_MODEL = "jane-translator"
DEFAULT_SUBTITLE_TRANSLATE_TIMEOUT = 20.0
SUBTITLE_SOURCE_LANG = "ja"          # bahasa sumber subtitle (LLM -> TTS Jepang)
SUBTITLE_TARGET_LANG = "id"          # bahasa target subtitle (Indonesia santai)

# Nilai SUBTITLE_TRANSLATOR yang berarti "nonaktif" (subtitle asli ditampilkan).
_SUBTITLE_TRANSLATOR_OFF = {"", "none", "off", "disabled", "false", "no", "0", "original", "raw", "ja", "japanese"}

# Pemisah dual subtitle (SHOW_DUAL_SUBTITLE=true): asli + terjemahan.
DUAL_SUBTITLE_SEPARATOR = "\n"

# Kutipan pembungkus yang kadang ditambahkan model terjemahan.
_RE_WRAP_QUOTES = re.compile(
    "^[\\s\"'`「『\"\u201c\u201d\u2018\u2019\u300c\u300d\u300e\u300f]+"
    "|[\\s\"'`」』\"\u201c\u201d\u2018\u2019\u300c\u300d\u300e\u300f]+$"
)
_RE_TRANSLATION_PREFIX = re.compile(
    r"^\s*(?:terjemahan|translation|bahasa\s+indonesia|indonesian|id)\s*[:：\-]\s*",
    re.IGNORECASE,
)
_RE_MARKDOWN_BOLD = re.compile(r"\*{1,2}([^*]+)\*{1,2}")
_RE_EMOJI_SUBTITLE = re.compile(
    "["
    "\U00010000-\U0010ffff"
    "\U0001F600-\U0001F64F"
    "\U0001F300-\U0001F5FF"
    "\U0001F680-\U0001F6FF"
    "\U0001F1E0-\U0001F1FF"
    "\u2600-\u26FF"
    "\u2700-\u27BF"
    "]+",
    flags=re.UNICODE,
)
_RE_MULTI_SPACE_SUBTITLE = re.compile(r"[ \t\u00a0]{2,}")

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


def _clean_translated_subtitle(text: str) -> str:
    """
    Bersihkan keluaran model terjemahan untuk ditampilkan sebagai subtitle:
    buang tag ekspresi, Markdown, emoji, kutip pembungkus, awalan "Terjemahan:",
    dan rapikan spasi. TIDAK menghapus isi dalam kurung.
    """
    cleaned = strip_emotion_tags(str(text or ""))
    cleaned = _RE_MARKDOWN_BOLD.sub(r"\1", cleaned)
    cleaned = cleaned.replace("**", "").replace("__", "")
    cleaned = _RE_EMOJI_SUBTITLE.sub("", cleaned)
    cleaned = _RE_TRANSLATION_PREFIX.sub("", cleaned)
    cleaned = _RE_WRAP_QUOTES.sub("", cleaned).strip()
    cleaned = _RE_MULTI_SPACE_SUBTITLE.sub(" ", cleaned)
    cleaned = re.sub(r"\s*\n\s*", " ", cleaned).strip()
    return cleaned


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

        # ---- Nama karakter (label pembicara subtitle) ----
        self.character_name = _env_str_os("CHARACTER_NAME", DEFAULT_CHARACTER_NAME)

        # ---- Profil karakter terpadu (Live2D + ekspresi + suara TTS + persona) ----
        self.character_profiles = load_character_profiles(force=True)
        configured_profile = _env_str_os("CHARACTER_PROFILE", "").strip()
        self.active_character = get_profile(configured_profile or None).profile_id
        # Profil eksplisit menang atas CHARACTER_NAME lama agar nama, persona,
        # sapaan, model Live2D, dan suara selalu sinkron.
        self._apply_character_profile(
            self.active_character,
            update_ui=False,
            use_env_name=not bool(configured_profile),
        )

        # ---- Terjemahan subtitle Jepang -> Bahasa Indonesia santai (paralel TTS) ----
        # SUBTITLE_TRANSLATOR=ollama -> terjemahan via server Ollama (model OLLAMA_TRANSLATOR_MODEL).
        # Nilai lain ("none"/"off"/kosong) -> nonaktifkan; subtitle asli tampil.
        self.subtitle_translator = _env_str_os("SUBTITLE_TRANSLATOR", SUBTITLE_TRANSLATOR_OLLAMA).lower()
        self.ollama_translator_model = _env_str_os("OLLAMA_TRANSLATOR_MODEL", DEFAULT_OLLAMA_TRANSLATOR_MODEL)
        self.subtitle_translate_timeout = max(
            0.1, _env_float("SUBTITLE_TRANSLATE_TIMEOUT", DEFAULT_SUBTITLE_TRANSLATE_TIMEOUT)
        )
        self.show_dual_subtitle = _env_bool("SHOW_DUAL_SUBTITLE", False)
        # Server Ollama untuk terjemahan subtitle (default: server LLM utama OLLAMA_BASE_URL).
        self.ollama_translator_base_url = _env_str_os(
            "OLLAMA_TRANSLATOR_BASE_URL",
            _env_str_os("OLLAMA_BASE_URL", "http://127.0.0.1:11434"),
        ).rstrip("/")

        self._translator_client: Optional[httpx.AsyncClient] = None
        self._subtitle_tasks: set[asyncio.Task] = set()
        self._subtitle_generation: int = 0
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

        # ---- Dual-mode UI state & interactive controls ----
        self.tts_enabled: bool = True
        self._text_input_queue: queue.Queue[str] = queue.Queue()
        self._stdin_reader_started: bool = False
        self._stdin_eof: bool = False

        # ---- Jembatan API JS + jendela dual-mode (main thread) ----
        self.window = DesktopAppWindow(
            avatar=self.avatar,
            on_toggle_mute=self.toggle_mute,
            on_stop_speaking=self.stop_speaking,
            on_close=self._handle_close,
            title="Jane Doe — 2D VTuber AI Assistant",
            on_mode_changed=self._on_ui_mode_changed,
            on_get_settings=self.get_ui_settings,
            on_set_llm_provider=self.set_llm_provider,
            on_set_tts_mode=self.set_tts_mode,
            on_set_vision=self.set_screen_vision,
            on_set_speech_speed=self.set_speech_speed,
            on_send_message=self.submit_chat_message,
            on_set_character=self.set_character,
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

        tray = getattr(self, "_tray", None)
        if tray is not None and hasattr(tray, "refresh_menu"):
            tray.refresh_menu()

        if hasattr(self, "get_ui_settings"):
            try:
                self.avatar.sync_settings(self.get_ui_settings())
            except Exception:
                pass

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

        # 2b) Batalkan terjemahan subtitle yang masih berjalan
        self._cancel_subtitle_tasks()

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
        logger.info("Menutup Jane Doe VTuber Assistant...")
        self._app_stop_event.set()
        self._listen_stop_event.set()
        self.interrupt_event.set()
        self.stop_speaking()
        self._cancel_subtitle_tasks()
        if self._barge_in is not None:
            self._barge_in.stop()

    def _handle_toggle_mute(self, muted: bool) -> None:  # kompatibel penamaan lama
        self.toggle_mute(muted)

    def _handle_stop_speaking(self) -> None:  # kompatibel penamaan lama
        self.stop_speaking()

    # ------------------------------------------------------------------
    # Tahap 7: visibility, reset bounds, clean shutdown
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # Dual-Mode UI & Settings Controllers
    # ------------------------------------------------------------------

    @property
    def ui_mode(self) -> str:
        """Current UI mode ('window' or 'overlay')."""
        return getattr(self.window, "ui_mode", "window")

    def set_ui_mode(self, mode: str) -> str:
        """Centralized controller to switch between Windowed and Overlay modes."""
        if hasattr(self.window, "set_ui_mode"):
            return self.window.set_ui_mode(mode)
        return "window"

    def toggle_ui_mode(self) -> str:
        """Toggle between Windowed Mode and Character-Only Overlay Mode."""
        if hasattr(self.window, "toggle_ui_mode"):
            return self.window.toggle_ui_mode()
        return "window"

    def _on_ui_mode_changed(self, _mode: str) -> None:
        tray = getattr(self, "_tray", None)
        if tray is not None and hasattr(tray, "refresh_menu"):
            tray.refresh_menu()

    # ------------------------------------------------------------------
    # Character Profile Controllers (Live2D + Expression + TTS)
    # ------------------------------------------------------------------

    def _apply_character_profile(
        self,
        profile_id: str,
        *,
        update_ui: bool = True,
        use_env_name: bool = False,
    ):
        """Apply a character profile to voice, LLM label, and Live2D frontend."""
        profile = get_profile(profile_id)
        self.active_character = profile.profile_id

        profile_name = str(
            (profile.llm or {}).get("character_name") or profile.display_name
        ).strip()
        env_name = _env_str_os("CHARACTER_NAME", "")
        self.character_name = env_name if (use_env_name and env_name) else profile_name

        voice = getattr(self, "voice", None)
        if voice is not None and hasattr(voice, "apply_character_tts"):
            try:
                voice.apply_character_tts(profile.tts_config())
            except Exception as exc:  # pragma: no cover - defensive
                logger.warning(f"Gagal menerapkan profil suara {profile.profile_id}: {exc}")

        brain = getattr(self, "brain", None)
        profile_model = str((profile.llm or {}).get("ollama_model") or "").strip()
        if brain is not None and profile_model:
            env_model = os.environ.get("OLLAMA_MODEL", "").strip()
            if not use_env_name or not env_model:
                brain.model = profile_model

        profile_prompt = str(getattr(profile, "system_prompt", "") or "").strip()
        if brain is not None and profile_prompt:
            apply_persona = getattr(brain, "apply_character_persona", None)
            if callable(apply_persona):
                try:
                    apply_persona(profile_prompt, self.character_name)
                except Exception as exc:  # pragma: no cover - defensive
                    logger.warning(
                        f"Gagal menerapkan persona {profile.profile_id}: {exc}"
                    )
            else:
                brain.system_prompt = profile_prompt
                brain.gemini_system_prompt = profile_prompt

        os.environ["CHARACTER_PROFILE"] = profile.profile_id
        if not use_env_name:
            os.environ["CHARACTER_NAME"] = self.character_name

        if update_ui:
            avatar = getattr(self, "avatar", None)
            if avatar is not None:
                try:
                    avatar.set_character_profile(profile.public_dict())
                except Exception as exc:  # pragma: no cover - defensive
                    logger.warning(f"Gagal mengganti model Live2D: {exc}")
        return profile

    def _character_greeting(self, profile=None) -> str:
        """Sapaan awal sesuai profil aktif (fallback memakai nama pembicara)."""
        if profile is None:
            profile = get_profile(getattr(self, "active_character", None) or None)
        greeting = str(getattr(profile, "greeting", "") or "").strip()
        if greeting:
            return greeting
        return f"Halo! Aku {self._speaker_name()}, siap nemenin kamu ngobrol hari ini~"

    def _announce_character_greeting(self, profile=None) -> str:
        """Tampilkan sapaan karakter aktif di subtitle + chat log."""
        greeting = self._character_greeting(profile)
        avatar = getattr(self, "avatar", None)
        if avatar is None or not greeting:
            return greeting
        try:
            avatar.set_emotion("sapa")
            avatar.show_subtitle(self._speaker_name(), greeting)
            avatar.add_chat_entry(
                "assistant", self._speaker_name(), greeting, "", "sapa"
            )
        except Exception as exc:  # pragma: no cover - defensive
            logger.warning(f"Gagal menampilkan sapaan karakter: {exc}")
        return greeting

    def set_character(self, character_id: str) -> dict[str, object]:
        """Switch Live2D model, expression mode, TTS voice, and LLM persona."""
        profile = self._apply_character_profile(character_id, update_ui=True)

        voice = getattr(self, "voice", None)
        if (
            voice is not None
            and bool(getattr(self, "tts_enabled", True))
            and not getattr(voice, "_loaded", False)
        ):
            try:
                voice.load()
                self._piper_available = bool(getattr(voice, "is_ready", False))
            except Exception as exc:  # pragma: no cover - defensive
                logger.warning(f"Gagal memuat pipeline suara karakter baru: {exc}")

        self._announce_character_greeting(profile)

        logger.info(
            f"Karakter aktif: {profile.display_name} "
            f"({profile.profile_id}) | mode={profile.expression_mode}"
        )
        settings = self.get_ui_settings()
        self.avatar.sync_settings(settings)
        return settings

    def get_ui_settings(self) -> dict[str, object]:
        """Return live backend settings snapshot for the Windowed Mode sidebar."""
        brain = getattr(self, "brain", None)
        voice = getattr(self, "voice", None)

        llm_status = (
            brain.get_llm_status()
            if brain is not None and hasattr(brain, "get_llm_status")
            else {
                "provider": getattr(brain, "llm_provider", "hybrid"),
                "gemini_configured": bool(getattr(brain, "gemini_client", None) is not None),
                "gemini_model": getattr(brain, "gemini_model", ""),
                "ollama_model": getattr(brain, "model", ""),
                "active_label": "Local Ollama" if getattr(brain, "llm_provider", "hybrid") == "ollama" else "Hybrid Gemini",
            }
        )

        tts_engine = str(getattr(voice, "tts_engine", "gpt-sovits") or "gpt-sovits")
        tts_enabled = bool(getattr(self, "tts_enabled", True))
        if tts_engine == "voicevox":
            raw_speed = float(getattr(voice, "voicevox_speed", 1.0) or 1.0)
        elif tts_engine == "piper":
            ls = float(getattr(voice, "length_scale", 1.0) or 1.0)
            raw_speed = 1.0 / ls if ls > 0 else 1.0
        else:
            raw_speed = float(getattr(voice, "gpt_sovits_speed", 0.95) or 0.95)
        speed = max(0.8, min(1.2, round(raw_speed, 2)))
        active_profile = get_profile(getattr(self, "active_character", None) or None)

        return {
            "mic_listening": not self.is_muted,
            "muted": self.is_muted,
            "text_only": bool(getattr(self, "text_only", False)),
            "llm_provider": llm_status.get("provider", "hybrid"),
            "llm_label": llm_status.get("active_label", "Hybrid Gemini"),
            "gemini_configured": bool(llm_status.get("gemini_configured", False)),
            "gemini_model": llm_status.get("gemini_model", ""),
            "ollama_model": llm_status.get("ollama_model", ""),
            "tts_enabled": tts_enabled,
            "tts_engine": tts_engine,
            "tts_mode": tts_engine if tts_enabled else "subtitle-only",
            "tts_ready": bool(getattr(voice, "is_ready", False)),
            "screen_vision": bool(getattr(self, "enable_vision", False)),
            "speech_speed": speed,
            "character_name": self._speaker_name(),
            "active_character": active_profile.profile_id,
            "active_character_name": active_profile.display_name,
            "expression_mode": active_profile.expression_mode,
            "characters": list_public_profiles(),
            "ui_mode": self.ui_mode,
        }

    def set_llm_provider(self, provider: str) -> dict[str, object]:
        """Switch LLM provider ('hybrid' or 'ollama') and push settings snapshot."""
        brain = getattr(self, "brain", None)
        if brain is not None:
            if hasattr(brain, "set_llm_provider"):
                brain.set_llm_provider(provider)
            else:
                brain.llm_provider = str(provider or "hybrid").strip().lower()
        settings = self.get_ui_settings()
        self.avatar.sync_settings(settings)
        return settings


        return self.brain.test_gemini_connection()


    def _resolve_brain(self):
        for attr in ('brain', '_brain'):
            b = getattr(self, attr, None)
            if b is not None and hasattr(b, 'get_gemini_config'):
                return b
        for owner_attr in ('app', '_app', 'assistant', '_assistant', 'controller', '_controller'):
            owner = getattr(self, owner_attr, None)
            if owner is not None:
                for attr in ('brain', '_brain'):
                    b = getattr(owner, attr, None)
                    if b is not None and hasattr(b, 'get_gemini_config'):
                        return b
        raise RuntimeError('CharacterBrain tidak ditemukan pada JS API bridge.')

    def get_gemini_config(self) -> dict:
        return self._resolve_brain().get_gemini_config()

    def set_gemini_config(self, api_key: str | None = None, model: str | None = None, persist: bool = True) -> dict:
        brain = self._resolve_brain()
        cfg = brain.set_gemini_config(api_key=api_key, model=model, persist=persist)
        cfg['llm_status'] = brain.get_llm_status()
        return cfg

    def test_gemini_connection(self) -> dict:
        return self._resolve_brain().test_gemini_connection()

    def set_tts_mode(self, mode_or_enabled: object) -> dict[str, object]:
        """Toggle TTS output between active engine (e.g. GPT-SoVITS) and Subtitle-Only."""
        if isinstance(mode_or_enabled, bool):
            enabled = mode_or_enabled
        else:
            raw = str(mode_or_enabled or "").strip().lower()
            enabled = raw not in ("subtitle-only", "subtitle", "off", "false", "0", "none")

        self.tts_enabled = enabled
        voice = getattr(self, "voice", None)
        if enabled and voice is not None:
            if not getattr(voice, "_loaded", False):
                try:
                    voice.load()
                except Exception as exc:
                    logger.warning(f"Failed to load voice pipeline on TTS enable: {exc}")
            self._piper_available = bool(getattr(voice, "is_ready", False))
        else:
            self._piper_available = False

        logger.info(f"TTS mode updated: {'enabled (' + getattr(voice, 'tts_engine', 'tts') + ')' if enabled else 'subtitle-only'}")
        settings = self.get_ui_settings()
        self.avatar.sync_settings(settings)
        return settings

    def set_screen_vision(self, enabled: bool) -> dict[str, object]:
        """Enable or disable On-Demand Screen Awareness (Vision)."""
        flag = bool(enabled)
        self.enable_vision = flag
        brain = getattr(self, "brain", None)
        if brain is not None:
            brain.enable_vision = flag
        logger.info(f"Screen Vision {'enabled' if flag else 'disabled'}.")
        settings = self.get_ui_settings()
        self.avatar.sync_settings(settings)
        return settings

    def set_speech_speed(self, speed: float) -> dict[str, object]:
        """Adjust TTS speech speed multiplier within [0.8, 1.2]."""
        try:
            clamped = max(0.8, min(1.2, round(float(speed), 2)))
        except (TypeError, ValueError):
            clamped = 0.95
        voice = getattr(self, "voice", None)
        if voice is not None:
            voice.gpt_sovits_speed = clamped
            voice.voicevox_speed = clamped
            voice.length_scale = round(1.0 / clamped, 3)
        logger.info(f"Speech speed updated to {clamped:.2f}x")
        settings = self.get_ui_settings()
        self.avatar.sync_settings(settings)
        return settings

    def submit_chat_message(self, text: str) -> bool:
        """Enqueue a text chat message from the Web UI and wake passive listening."""
        clean = str(text or "").strip()
        if not clean:
            return False
        q = getattr(self, "_text_input_queue", None)
        if q is None:
            q = queue.Queue()
            self._text_input_queue = q
        q.put(clean)
        # Wake passive ear.listen() if currently waiting for microphone speech
        listen_stop = getattr(self, "_listen_stop_event", None)
        if listen_stop is not None:
            listen_stop.set()
        logger.info(f"Queued UI chat message ({len(clean)} chars).")
        return True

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

            self._tray = SystemTray(self, title="Jane Doe")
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
                on_toggle_mode=self.toggle_ui_mode,
                hotkey_toggle_mode=_env_str_os("HOTKEY_TOGGLE_MODE", "ctrl+shift+o"),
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
        self.avatar.show_subtitle(self._speaker_name(), "Bentar ya, aku lagi nyiapin suara dan telingaku dulu...")

        # 1. Voice Pipeline (GPT-SoVITS / VOICEVOX / Piper + RVC ONNX)
        try:
            await asyncio.to_thread(self.voice.load)
            if getattr(self, "tts_enabled", True):
                self._piper_available = self.voice.is_ready
            else:
                self._piper_available = False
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
                    self._speaker_name(), "Aduh, modul telinga STT gagal dimuat. Cek log terminal ya!"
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

        self.avatar.set_status(STATUS_READY)
        self._announce_character_greeting()
        if hasattr(self, "get_ui_settings"):
            try:
                self.avatar.sync_settings(self.get_ui_settings())
            except Exception:
                pass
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
        self.avatar.add_chat_entry("user", "You", user_text, "", "")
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
            # Suara (GPT-SoVITS) sudah selesai; baru sekarang tunggu subtitle
            # terjemahan selesai. Tidak menambah jeda suara (sudah di luar jalur audio).
            await self._drain_subtitle_tasks()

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

    # ------------------------------------------------------------------
    # Terjemahan Subtitle (Jepang -> Bahasa Indonesia santai) — paralel TTS
    # ------------------------------------------------------------------

    def _speaker_name(self) -> str:
        """Nama pembicara untuk subtitle (selalu ikut karakter aktif)."""
        name = getattr(self, "character_name", None)
        if isinstance(name, str) and name.strip():
            return name.strip()
        profile = get_profile(getattr(self, "active_character", None) or None)
        return str(
            (profile.llm or {}).get("character_name")
            or profile.display_name
            or "Jane"
        ).strip()

    def _next_subtitle_generation(self) -> int:
        gen = int(getattr(self, "_subtitle_generation", 0) or 0) + 1
        self._subtitle_generation = gen
        return gen

    def _subtitle_translation_enabled(self) -> bool:
        """Terjemahan subtitle aktif hanya bila SUBTITLE_TRANSLATOR=ollama."""
        raw = getattr(self, "subtitle_translator", None)
        if raw is None or str(raw).strip() == "":
            raw = _env_str_os("SUBTITLE_TRANSLATOR", SUBTITLE_TRANSLATOR_OLLAMA)
        value = str(raw).strip().lower()
        if value in _SUBTITLE_TRANSLATOR_OFF:
            return False
        return value == SUBTITLE_TRANSLATOR_OLLAMA

    def _subtitle_translator_model(self) -> str:
        model = getattr(self, "ollama_translator_model", None)
        if isinstance(model, str) and model.strip():
            return model.strip()
        return _env_str_os("OLLAMA_TRANSLATOR_MODEL", DEFAULT_OLLAMA_TRANSLATOR_MODEL)

    def _subtitle_translate_timeout(self) -> float:
        raw = getattr(self, "subtitle_translate_timeout", None)
        if raw is None:
            raw = _env_float("SUBTITLE_TRANSLATE_TIMEOUT", DEFAULT_SUBTITLE_TRANSLATE_TIMEOUT)
        try:
            return max(0.1, float(raw))
        except (ValueError, TypeError):
            return DEFAULT_SUBTITLE_TRANSLATE_TIMEOUT

    def _show_dual_subtitle(self) -> bool:
        raw = getattr(self, "show_dual_subtitle", None)
        if raw is None:
            return _env_bool("SHOW_DUAL_SUBTITLE", False)
        if isinstance(raw, str):
            return raw.strip().lower() in ("1", "true", "yes", "on")
        return bool(raw)

    def _ollama_translator_base_url(self) -> str:
        base = getattr(self, "ollama_translator_base_url", None)
        if isinstance(base, str) and base.strip():
            return base.strip().rstrip("/")
        brain_url = getattr(self.brain, "base_url", None)
        if isinstance(brain_url, str) and brain_url.strip() and "://" in brain_url:
            return brain_url.strip().rstrip("/")
        return _env_str_os("OLLAMA_BASE_URL", "http://127.0.0.1:11434").rstrip("/")

    def _get_translator_client(self, timeout: float) -> httpx.AsyncClient:
        """HTTP client khusus terjemahan subtitle (server Ollama)."""
        client = getattr(self, "_translator_client", None)
        if client is None or client.is_closed:
            client = httpx.AsyncClient(
                base_url=self._ollama_translator_base_url(),
                timeout=httpx.Timeout(timeout, connect=min(timeout, 5.0)),
                headers={"Content-Type": "application/json"},
            )
            self._translator_client = client
        return client

    async def _request_ollama_translation(self, source: str, timeout: float) -> Optional[str]:
        """
        POST Ollama `/api/chat` (stream=False) ke model terjemahan `jane-translator`.
        Kembalikan teks terjemahan mentah, atau None bila respons tak terduga.
        """
        payload = {
            "model": self._subtitle_translator_model(),
            "messages": [
                {"role": "user", "content": source},
            ],
            "stream": False,
            # Ringkas & deterministik; prompt penerjemahan ada di Modelfile `jane-translator`.
            "options": {"temperature": 0.4, "num_predict": 160, "num_ctx": 512},
        }
        client = self._get_translator_client(timeout)
        resp = await client.post("/api/chat", json=payload, timeout=timeout)
        resp.raise_for_status()
        data = resp.json()
        message = data.get("message") or {}
        content = message.get("content")
        if content is None:
            content = data.get("response") or data.get("content")
        if content is None:
            return None
        return str(content)

    async def _translate_subtitle_text(self, text: str, timeout: Optional[float] = None) -> str:
        """
        Terjemahkan subtitle Jepang -> Bahasa Indonesia santai via server Ollama.

        - Dibungkus `asyncio.wait_for(timeout=SUBTITLE_TRANSLATE_TIMEOUT)`.
        - GAGAL/timeout/server mati/model kosong -> KEMBALIKAN TEKS ASLI (fallback).
        - `asyncio.CancelledError` diteruskan (interupsi).
        """
        source = (text or "").strip()
        if not source:
            return source
        if timeout is None:
            timeout = self._subtitle_translate_timeout()
        try:
            timeout = max(0.1, float(timeout))
        except (ValueError, TypeError):
            timeout = DEFAULT_SUBTITLE_TRANSLATE_TIMEOUT

        try:
            raw = await asyncio.wait_for(
                self._request_ollama_translation(source, timeout),
                timeout=timeout,
            )
        except asyncio.CancelledError:
            raise
        except Exception as e:
            logger.warning(
                f"Terjemahan subtitle gagal/timeout ({timeout:.2f}s): {e}; pakai teks asli."
            )
            return source

        if raw is None:
            return source
        translated = _clean_translated_subtitle(raw)
        if not translated:
            return source
        return translated

    def _compose_subtitle_text(self, original: str, translated: Optional[str]) -> str:
        """Susun teks subtitle akhir (single: terjemahan; dual: asli + terjemahan)."""
        original = (original or "").strip()
        translated = (translated or "").strip()
        if not translated or translated == original:
            return original
        if self._show_dual_subtitle():
            return f"{original}{DUAL_SUBTITLE_SEPARATOR}{translated}"
        return translated

    async def _apply_translated_subtitle(self, speaker: str, original: str, generation: int) -> None:
        """Task latar: terjemahkan lalu perbarui subtitle; tidak menyentuh jalur suara."""
        try:
            translated = await self._translate_subtitle_text(original)
            # Abaikan hasil usang (kalimat baru sudah tampil).
            if generation != int(getattr(self, "_subtitle_generation", 0) or 0):
                return
            # Jangan reset ekspresi/suara; hanya perbarui teks subtitle.
            self.avatar.show_subtitle(speaker, self._compose_subtitle_text(original, translated))
        except asyncio.CancelledError:
            raise
        except Exception as e:  # pragma: no cover - subtitle tidak boleh merusak pipeline
            logger.debug(f"Pembaruan subtitle terjemahan error: {e}")

    def _schedule_subtitle_translation(self, speaker: str, original: str, generation: int) -> None:
        """Jalankan terjemahan subtitle sebagai asyncio task paralel (fire-and-forget)."""
        try:
            task = asyncio.create_task(self._apply_translated_subtitle(speaker, original, generation))
        except RuntimeError as e:  # tidak ada event loop berjalan
            logger.debug(f"Terjemahan subtitle tidak dijadwalkan: {e}")
            return
        tasks = getattr(self, "_subtitle_tasks", None)
        if tasks is None:
            tasks = set()
            self._subtitle_tasks = tasks
        tasks.add(task)
        task.add_done_callback(tasks.discard)
        # Swallow exception (kalau ada) agar tidak "Task exception was never retrieved".
        task.add_done_callback(self._swallow_task_exception)

    @staticmethod
    def _swallow_task_exception(task: "asyncio.Task") -> None:
        if task.cancelled():
            return
        try:
            task.exception()
        except Exception:
            pass

    async def _drain_subtitle_tasks(self) -> None:
        """Tunggu selesai task terjemahan subtitle yang masih jalan (setelah suara selesai)."""
        tasks = [t for t in list(getattr(self, "_subtitle_tasks", set()) or set()) if not t.done()]
        if not tasks:
            return
        await asyncio.gather(*tasks, return_exceptions=True)

    def _cancel_subtitle_tasks(self) -> None:
        """Batalkan semua task terjemahan subtitle yang masih jalan (interupsi/berhenti)."""
        tasks = list(getattr(self, "_subtitle_tasks", set()) or set())
        if not tasks:
            return
        loop = getattr(self, "_loop", None)
        for task in tasks:
            if task.done():
                continue
            try:
                if loop is not None and loop.is_running():
                    loop.call_soon_threadsafe(task.cancel)
                else:
                    task.cancel()
            except RuntimeError:
                pass

    async def _close_translator_client(self) -> None:
        """Tutup HTTP client terjemahan subtitle saat shutdown."""
        client = getattr(self, "_translator_client", None)
        self._translator_client = None
        if client is not None and not client.is_closed:
            try:
                await client.aclose()
            except Exception as e:
                logger.debug(f"Tutup translator client warning: {e}")

    async def _speak_segment(self, seg: SpeechSegment, sentence_queue: queue.Queue) -> None:
        """Sintesis (Piper + RVC) + playback + subtitle + emosi + RMS lip-sync satu kalimat."""
        if self.interrupt_event.is_set() or self._app_stop_event.is_set():
            return

        # Emotion + subtitle (clean, emotion tags removed).
        clean_text = sanitize_for_tts(strip_emotion_tags(seg.teks))
        emotion = normalize_emotion(seg.emosi)
        if emotion not in VALID_EMOTIONS:
            emotion = NEUTRAL_EMOTION
        self.avatar.set_emotion(emotion)

        if not clean_text:
            return

        speaker = self._speaker_name()
        if not self.interrupt_event.is_set():
            self.avatar.set_status(STATUS_SPEAKING)

        tts_active = bool(getattr(self, "tts_enabled", True)) and bool(getattr(self, "_piper_available", False))

        # --- Case 1: `||` separator present (1-pass bilingual Gemini output) ---
        if BILINGUAL_SEPARATOR in clean_text:
            jp_part, id_part = clean_text.split(BILINGUAL_SEPARATOR, 1)
            jp_text = jp_part.strip()
            id_text = id_part.strip()
            if tts_active:
                # Synthesize Japanese only; do NOT call _translate_ja_to_id_async() again.
                audio, sr, _metrics = await self._synthesize_safe(jp_text)
            else:
                audio, sr = None, 32000
        # --- Case 2: single-language segment (Ollama fallback / no `||`) ---
        else:
            jp_text = clean_text.strip()
            if tts_active:
                # Synthesis + JP->ID translation run in parallel.
                synth_task = self._synthesize_safe(jp_text)   # asyncio.to_thread(voice.synthesize, jp)
                trans_task = asyncio.create_task(self._translate_ja_to_id_async(jp_text))
                (audio, sr, _metrics), id_text = await asyncio.gather(synth_task, trans_task)
            else:
                audio, sr = None, 32000
                id_text = await self._translate_ja_to_id_async(jp_text)

        if not jp_text or self.interrupt_event.is_set() or self._app_stop_event.is_set():
            return

        id_text = (id_text or "").strip() or jp_text
        subtitle_text = self._build_subtitle_text(jp_text, id_text)
        jp_for_log = jp_text if jp_text != id_text else ""

        if not tts_active:
            if not getattr(self, "_warned_no_piper", False):
                logger.info("Subtitle-only mode active (audio synthesis skipped).")
                self._warned_no_piper = True
            # Emit a single subtitle update + chat entry.
            self.avatar.show_subtitle(speaker, subtitle_text)
            self.avatar.add_chat_entry("assistant", speaker, id_text, jp_for_log, emotion)
            self._speaking_flag.set()
            try:
                read_sec = min(3.0, max(0.4, len(jp_text) * 0.045))
                waited = 0.0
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
            if audio is None or len(audio) == 0:
                return
            # Emit a single subtitle + chat entry right before playback; brief render delay.
            self.avatar.show_subtitle(speaker, subtitle_text)
            self.avatar.add_chat_entry("assistant", speaker, id_text, jp_for_log, emotion)
            await asyncio.sleep(0.06)
            self._speaking_flag.set()
            await asyncio.to_thread(
                self.voice.play_audio,
                audio,
                sr,
                self.avatar.set_mouth_from_rms,   # RMS amplitude -> setMouthOpen
            )
        except asyncio.CancelledError:
            self.voice.stop()
            raise
        except Exception as e:
            logger.error(f"Error TTS/playback kalimat: {e}")
        finally:
            self._speaking_flag.clear()
            self.avatar.set_mouth_open(0.0)

    async def _synthesize_safe(self, jp_text: str):
        try:
            return await asyncio.to_thread(self.voice.synthesize, jp_text)
        except asyncio.CancelledError:
            raise
        except Exception as e:  # noqa: BLE001
            logger.error(f"Error TTS kalimat: {e}")
            return None, getattr(self.voice, "piper_sample_rate", 32000) or 32000, None

    async def _translate_ja_to_id_async(self, jp_text: str) -> str:
        """Translate Japanese -> casual Indonesian (Case 2), in parallel with TTS; fall back to source."""
        source = (jp_text or "").strip()
        if not source or not self._subtitle_translation_enabled():
            return source
        try:
            return await self._translate_subtitle_text(source)
        except asyncio.CancelledError:
            raise
        except Exception as e:  # noqa: BLE001
            logger.debug(f"_translate_ja_to_id_async error: {e}; using original text.")
            return source

    def _build_subtitle_text(self, jp_text: str, id_text: str) -> str:
        """SHOW_DUAL_SUBTITLE=true -> `id_text\\n(jp_text)`; false -> `id_text`."""
        jp_text = (jp_text or "").strip()
        id_text = (id_text or "").strip()
        if self._show_dual_subtitle():
            return f"{id_text}\n({jp_text})"
        return id_text

    # ------------------------------------------------------------------
    # Input user (VAD + Whisper STT atau terminal)
    # ------------------------------------------------------------------

    def _ensure_stdin_reader(self) -> None:
        """Start a single daemon thread reading terminal stdin lines into _text_input_queue."""
        if getattr(self, "_stdin_reader_started", False) or getattr(self, "_stdin_eof", False):
            return
        q = getattr(self, "_text_input_queue", None)
        if q is None:
            return
        self._stdin_reader_started = True

        def _reader() -> None:
            while not self._app_stop_event.is_set():
                try:
                    line = input("\nKamu > ")
                except EOFError:
                    self._stdin_eof = True
                    # If running purely headless without a GUI window, stop loop on EOF
                    if getattr(self, "window", None) is None:
                        self._app_stop_event.set()
                    return
                except Exception:
                    self._stdin_eof = True
                    return
                cleaned = str(line or "").strip()
                if cleaned:
                    q.put(cleaned)

        threading.Thread(target=_reader, name="vtuber-stdin-reader", daemon=True).start()

    def _pop_queued_chat_text(self) -> Optional[str]:
        q = getattr(self, "_text_input_queue", None)
        if q is None:
            return None
        try:
            text = q.get_nowait()
            return str(text).strip() or None
        except queue.Empty:
            return None

    async def _get_user_input(self) -> str:
        """Read next user input from Web UI chat queue, microphone (STT), or terminal."""
        queued = self._pop_queued_chat_text()
        if queued:
            return queued

        if self.text_only or self.ear is None:
            self.avatar.set_status("Menunggu ketikan...")
            q = getattr(self, "_text_input_queue", None)
            if q is None:
                try:
                    text = await asyncio.to_thread(input, "\nKamu > ")
                    return text.strip()
                except EOFError:
                    self._app_stop_event.set()
                    return ""

            self._ensure_stdin_reader()
            while not self._app_stop_event.is_set():
                queued = self._pop_queued_chat_text()
                if queued:
                    return queued
                await asyncio.sleep(0.05)
            return ""

        # Wait while mic is muted, but still process Web UI text chat immediately
        while self._muted_event.is_set() and not self._app_stop_event.is_set():
            queued = self._pop_queued_chat_text()
            if queued:
                return queued
            self.avatar.set_status(STATUS_MUTED)
            await asyncio.sleep(0.12)

        # Tahap 7 Push-to-Talk: only record while PTT hotkey is held, while allowing UI text chat
        if self.ptt_mode:
            while not self._ptt_active.is_set() and not self._app_stop_event.is_set():
                queued = self._pop_queued_chat_text()
                if queued:
                    return queued
                self.avatar.set_status(STATUS_MUTED)
                await asyncio.sleep(0.1)

        if self._app_stop_event.is_set():
            return ""

        queued = self._pop_queued_chat_text()
        if queued:
            return queued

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
            queued = self._pop_queued_chat_text()
            if queued and not (text or "").strip():
                return queued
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
            f"Loop percakapan Jane Doe aktif. Sliding window: "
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
            self._cancel_subtitle_tasks()
            await self._close_translator_client()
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
        self.avatar.show_subtitle(self._speaker_name(), "Memuat model...")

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
                self.avatar.set_ui_mode(self.ui_mode)
                self.avatar.sync_settings(self.get_ui_settings())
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
    parser = argparse.ArgumentParser(description="Jane Doe - 2D VTuber AI Assistant")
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

    logger.info(f"Memulai Jane Doe - 2D VTuber AI Assistant... (base={PROJECT_ROOT})")
    assistant = VTuberAssistant(text_only=args.text_only)
    try:
        assistant.run(debug=args.debug)
    except KeyboardInterrupt:
        assistant._handle_close()


if __name__ == "__main__":
    main()
