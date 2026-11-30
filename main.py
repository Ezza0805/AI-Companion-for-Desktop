"""
main.py — Entry Point: Jian 2D VTuber AI Assistant (Tahap 6: Integrasi Penuh)
=============================================================================
Menghubungkan seluruh pipeline lokal (Hybrid CPU + GPU):
  1. Telinga (STT) : core/stt.py    -> SileroVAD (ONNX) + Faster-Whisper (CPU int8)
  2. Otak (LLM)    : core/llm.py    -> Ollama vtuber-gemma (15 tag ekspresi per kalimat)
  3. Suara (TTS)   : core/voice.py  -> piper.exe (CPU) -> RVC v2 ONNX (GPU CUDA)
  4. Avatar & UI   : core/avatar.py + ui/app_window.py -> PyWebView Desktop Pet

Jalankan:
    python main.py
    python main.py --text-only   # Mode ketik terminal (tanpa mikrofon)
"""

from __future__ import annotations

import argparse
import asyncio
import sys
import threading
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from loguru import logger

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

load_dotenv(dotenv_path=PROJECT_ROOT / ".env", override=False)

from core.avatar import AvatarController
from core.llm import CharacterBrain, VTuberResponse
from core.stt import LocalEar
from core.voice import AnimeVoicePipeline
from ui.app_window import DesktopAppWindow


def check_python_version() -> None:
    """Verifikasi versi Python minimal yang dibutuhkan."""
    major, minor = sys.version_info.major, sys.version_info.minor
    if (major, minor) < (3, 13):
        print(f"[ERROR] Python 3.13+ diperlukan. Versi aktif: {sys.version}")
        sys.exit(1)


class VTuberAssistant:
    """Orkestrator utama yang mengikat STT, LLM, TTS, Avatar, dan Desktop UI."""

    def __init__(self, text_only: bool = False) -> None:
        self.text_only = text_only

        self.avatar = AvatarController()
        self.brain = CharacterBrain()
        self.voice = AnimeVoicePipeline()
        self.ear: Optional[LocalEar] = None if text_only else LocalEar()

        self._app_stop_event = threading.Event()
        self._listen_interrupt_event = threading.Event()
        self._speech_cancel_event = threading.Event()
        self._is_muted_event = threading.Event()

        self._piper_available = False
        self._warned_no_piper = False

        self.window = DesktopAppWindow(
            avatar=self.avatar,
            on_toggle_mute=self._handle_toggle_mute,
            on_stop_speaking=self._handle_stop_speaking,
            on_close=self._handle_close,
            title="Jian — 2D VTuber AI Assistant",
        )

    # ------------------------------------------------------------------
    # Callbacks dari Mini-HUD
    # ------------------------------------------------------------------

    def _handle_toggle_mute(self, muted: bool) -> None:
        if muted:
            self._is_muted_event.set()
            self._listen_interrupt_event.set()
            logger.info("Mikrofon di-mute dari HUD.")
        else:
            self._is_muted_event.clear()
            self._listen_interrupt_event.clear()
            logger.info("Mikrofon diaktifkan kembali dari HUD.")

    def _handle_stop_speaking(self) -> None:
        self._speech_cancel_event.set()
        self.voice.stop()
        self.avatar.set_mouth_open(0.0)
        logger.info("Playback suara dihentikan oleh pengguna.")

    def _handle_close(self) -> None:
        logger.info("Menutup Jian VTuber Assistant...")
        self._app_stop_event.set()
        self._listen_interrupt_event.set()
        self._speech_cancel_event.set()
        self.voice.stop()

    # ------------------------------------------------------------------
    # Startup & Pipeline Initialization
    # ------------------------------------------------------------------

    async def _initialize_components(self) -> bool:
        """Muat model Voice, STT, dan cek koneksi Ollama."""
        self.avatar.set_status("Memuat AI...")
        self.avatar.set_emotion("pikir")
        self.avatar.show_subtitle("Jian", "Bentar ya, aku lagi nyiapin suara dan telingaku dulu...")

        # 1. Voice Pipeline (Piper + RVC ONNX)
        try:
            await asyncio.to_thread(self.voice.load)
            self._piper_available = (
                self.voice.piper_exe_path.is_file()
                and self.voice.piper_model_path.is_file()
            )
            if not self._piper_available:
                logger.warning(
                    "piper.exe atau model Piper belum ditemukan; berjalan dalam mode subtitle saja."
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
                    "Jian",
                    "Aduh, modul telinga STT gagal dimuat. Cek log terminal ya!",
                )
                return False

        # 3. Ollama LLM Check
        ollama_ok = await self.brain.ping()
        if ollama_ok:
            logger.success(f"Ollama terhubung di {self.brain.base_url} (model={self.brain.model})")
        else:
            logger.warning(
                f"Ollama belum merespons di {self.brain.base_url}. "
                "Respons fallback akan digunakan sampai Ollama aktif."
            )

        self.avatar.set_emotion("sapa")
        self.avatar.set_status("Siap")
        self.avatar.show_subtitle("Jian", "Halo! Aku Jian, siap nemenin kamu ngobrol hari ini~")
        return True

    # ------------------------------------------------------------------
    # Eksekusi satu respons Jian (per segmen [emosi] + teks)
    # ------------------------------------------------------------------

    async def _perform_response(self, response: VTuberResponse) -> None:
        """Ucapkan setiap segmen kalimat sambil memperbarui ekspresi dan lip-sync."""
        self._speech_cancel_event.clear()
        self.avatar.set_status("Berbicara...")

        try:
            for seg in response.segments:
                if self._app_stop_event.is_set() or self._speech_cancel_event.is_set():
                    break

                self.avatar.set_emotion(seg.emosi)
                self.avatar.show_subtitle("Jian", seg.teks)

                if self._piper_available:
                    try:
                        audio, sr, _metrics = await asyncio.to_thread(
                            self.voice.synthesize, seg.teks
                        )
                        if self._app_stop_event.is_set() or self._speech_cancel_event.is_set():
                            break
                        await asyncio.to_thread(
                            self.voice.play_audio,
                            audio,
                            sr,
                            self.avatar.set_mouth_from_rms,
                        )
                    except Exception as e:
                        logger.error(f"Error TTS saat memutar segmen: {e}")
                else:
                    if not self._warned_no_piper:
                        logger.info("Mode tanpa audio: aset Piper belum tersedia.")
                        self._warned_no_piper = True
                    # Beri jeda baca singkat agar pergantian ekspresi tetap terlihat
                    read_sec = min(3.0, max(1.0, len(seg.teks) * 0.045))
                    await asyncio.sleep(read_sec)
        finally:
            self.avatar.set_mouth_open(0.0)

    # ------------------------------------------------------------------
    # Input User (Voice STT atau Terminal Text)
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
        while self._is_muted_event.is_set() and not self._app_stop_event.is_set():
            self.avatar.set_status("Mic Muted")
            await asyncio.sleep(0.15)

        if self._app_stop_event.is_set():
            return ""

        self._listen_interrupt_event.clear()
        self.avatar.set_status("Mendengarkan...")

        def _on_speech_start() -> None:
            self.avatar.set_status("Merekam suara...")

        try:
            text = await asyncio.to_thread(
                self.ear.listen,
                "id",
                1,
                self._listen_interrupt_event,
                _on_speech_start,
            )
            return text.strip()
        except Exception as e:
            logger.error(f"Error STT listen(): {e}")
            await asyncio.sleep(0.5)
            return ""

    # ------------------------------------------------------------------
    # Main Async Pipeline Loop
    # ------------------------------------------------------------------

    async def _async_loop(self) -> None:
        if not self.avatar.wait_until_ready(timeout=15.0):
            logger.error("Timeout menunggu jendela PyWebView siap.")
            return

        ok = await self._initialize_components()
        if not ok:
            return

        logger.info("Loop percakapan Jian aktif.")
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

                logger.info(f"User: {user_text}")
                self.avatar.show_subtitle("Kamu", user_text)
                self.avatar.set_status("Berpikir...")
                self.avatar.set_emotion("pikir")

                response = await self.brain.chat(user_text)
                if self._app_stop_event.is_set():
                    break

                await self._perform_response(response)

                if not self._app_stop_event.is_set():
                    self.avatar.set_status(
                        "Mic Muted" if self._is_muted_event.is_set() else "Siap"
                    )
        finally:
            await self.brain.close()
            self.voice.stop()
            logger.info("Loop percakapan selesai.")

    def _background_entry(self) -> None:
        """Jalankan event loop asyncio pipeline di background thread."""
        try:
            asyncio.run(self._async_loop())
        except Exception as e:
            logger.exception(f"Unhandled error di pipeline loop: {e}")

    def run(self, debug: bool = False) -> None:
        """Jalankan jendela UI di main thread + pipeline AI di background thread."""
        self.window.run(on_ready=self._background_entry, debug=debug)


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

    logger.info("Memulai Jian — 2D VTuber AI Assistant...")
    assistant = VTuberAssistant(text_only=args.text_only)
    try:
        assistant.run(debug=args.debug)
    except KeyboardInterrupt:
        assistant._handle_close()


if __name__ == "__main__":
    main()
