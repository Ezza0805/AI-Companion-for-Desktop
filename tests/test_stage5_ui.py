"""
tests/test_stage5_ui.py — Uji Mandiri Tahap 5: Avatar & Desktop UI
===================================================================
Jalankan:
    python tests/test_stage5_ui.py

Pengujian otomatis di background thread saat jendela desktop pet terbuka:
  1. Siklus 6 emosi wajah (netral -> senang -> kesal -> kaget -> malu -> berpikir)
     beserta pembaruan subtitle setiap 2 detik.
  2. Simulasi gerakan mulut lip-sync (gelombang buka-tutup 0.0 - 1.0).
  3. Jika bin/piper/piper.exe & model Piper sudah tersedia, ucapkan 1 kalimat
     uji coba Bahasa Indonesia sambil menggerakkan mulut mengikuti RMS suara asli.

Tekan tombol Mute/Unmute, Stop Suara, atau geser karakter untuk mencoba HUD.
Klik tombol × di pojok HUD untuk menutup aplikasi.
"""

from __future__ import annotations

import math
import sys
import threading
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dotenv import load_dotenv
load_dotenv(dotenv_path=PROJECT_ROOT / ".env", override=False)

from loguru import logger

logger.remove()
logger.add(
    sys.stderr,
    format="<green>{time:HH:mm:ss}</green> | <level>{level:<8}</level> | {message}",
    level="INFO",
    colorize=True,
)

from core.avatar import AvatarController
from ui.app_window import DesktopAppWindow

EMOTION_DEMO_STEPS = [
    ("sapa", "Halo juga! Ini ekspresi sapa aku sambil melambai~"),
    ("netral", "Kalau lagi ngobrol santai biasa, ekspresiku seperti ini."),
    ("senang", "Yeay! Aku senang banget bisa tampil langsung di desktop kamu!"),
    ("malu", "Eh, dipuji begitu jadi salah tingkah nih aku..."),
    ("cinta", "Semangat terus ya ngerjain proyeknya, aku dukung penuh!"),
    ("pikir", "Hmm, bentar ya... aku lagi mikir dulu nih."),
    ("sombong", "Heh, soal beginian mah gampang banget buat aku!"),
    ("melet", "Wleee! Kena tipu kan barusan, bercanda kok!"),
    ("cemberut", "Hmph! Masa aku dicuekin sih, pipi aku ngembang nih."),
    ("kesal", "Dih, receh banget sih candaan kamu hari ini."),
    ("marah", "Eh jangan keterlaluan gitu dong, aku beneran negur nih!"),
    ("suram", "Aduh, nyesek banget rasanya kalau file kerjaan lupa di-save..."),
    ("nangis", "Huhu, sabar ya, semoga masih ada salinan otomatisnya."),
    ("kaget", "Hah, seriusan?! Kok bisa tiba-tiba mati sih laptopnya?!"),
    ("mimisan", "Wah gila, hasilnya keren banget sampai bikin syok!"),
]


def check_dependencies() -> bool:
    missing = []
    for pkg, name in [
        ("webview", "pywebview"),
        ("numpy", "numpy"),
        ("dotenv", "python-dotenv"),
        ("loguru", "loguru"),
    ]:
        try:
            __import__(pkg)
        except ImportError:
            missing.append(name)

    if missing:
        print("\n[FAIL] Dependensi berikut belum terinstall di .venv:")
        for m in missing:
            print(f"       pip install {m}")
        return False
    return True


def run_ui_simulation(
    avatar: AvatarController,
    stop_event: threading.Event,
    voice_ref: dict,
) -> None:
    """Jalankan skenario uji UI otomatis setelah halaman web selesai dimuat."""
    if not avatar.wait_until_ready(timeout=10.0):
        logger.error("Timeout menunggu AvatarController siap.")
        return

    logger.info("Memulai simulasi Tahap 5 (15 ekspresi Jian + lip-sync)...")

    # --- 1. Uji 15 Perubahan Ekspresi + Subtitle tiap 1.5 detik ---
    avatar.set_status("Uji Ekspresi Jian...")
    total_steps = len(EMOTION_DEMO_STEPS)
    for idx, (emotion, subtitle) in enumerate(EMOTION_DEMO_STEPS, start=1):
        if stop_event.is_set():
            return
        logger.info(f"[{idx}/{total_steps}] Emosi -> {emotion}")
        avatar.set_emotion(emotion)
        avatar.show_subtitle("Jian", subtitle)

        if stop_event.wait(1.5):
            return

    # --- 2. Uji Simulasi Lip-Sync Gelombang (0.0 - 1.0) ---
    if stop_event.is_set():
        return
    logger.info("Memulai simulasi gelombang lip-sync (0.0 - 1.0)...")
    avatar.set_emotion("senang")
    avatar.set_status("Berbicara... (Simulasi)")
    avatar.show_subtitle("Jian", "Tes gerakan mulut lip-sync dari 0.0 sampai 1.0 secara mulus!")

    sim_start = time.perf_counter()
    while time.perf_counter() - sim_start < 2.6:
        if stop_event.is_set():
            avatar.set_mouth_open(0.0)
            return
        t = time.perf_counter() - sim_start
        # Gelombang gabungan agar bukaan mulut bervariasi alami 0.0..1.0
        wave = 0.5 + 0.5 * math.sin(t * 14.0) * math.sin(t * 3.7)
        avatar.set_mouth_open(max(0.0, min(1.0, wave)))
        time.sleep(0.025)

    avatar.set_mouth_open(0.0)

    # --- 3. Uji Suara Nyata Piper (jika tersedia dari Tahap 4) ---
    if stop_event.is_set():
        return

    try:
        from core.voice import AnimeVoicePipeline

        voice = AnimeVoicePipeline()
        if voice.piper_exe_path.is_file() and voice.piper_model_path.is_file():
            voice_ref["voice"] = voice
            voice.load()

            test_line = "Halo! Aku Jian, sekarang mulut aku bergerak sinkron dengan suara asli dari Piper!"
            logger.info("Aset Piper ditemukan — mengucapkan kalimat uji dengan lip-sync RMS asli...")
            avatar.set_emotion("senang")
            avatar.set_status("Berbicara...")
            avatar.show_subtitle("Jian", test_line)

            voice.speak(
                test_line,
                on_amplitude=avatar.set_mouth_from_rms,
                blocking=True,
            )
            avatar.set_mouth_open(0.0)
            logger.success("Playback suara Piper + lip-sync RMS selesai.")
        else:
            logger.info(
                "Aset piper.exe / model Piper belum ditempatkan — "
                "uji suara real-time dilewati (simulasi gelombang sudah selesai)."
            )
    except Exception as e:
        logger.warning(f"Uji suara Piper dilewati karena error: {e}")

    if not stop_event.is_set():
        avatar.set_emotion("netral")
        avatar.set_status("Siap")
        avatar.show_subtitle(
            "Jian",
            "Simulasi Tahap 5 selesai! Coba geser aku atau klik tombol Mute / Stop / ×.",
        )
        logger.success("Simulasi Tahap 5 selesai. Jendela tetap terbuka untuk uji interaktif.")


def main() -> None:
    print()
    print("=" * 64)
    print("  2D VTuber AI Assistant — Uji Mandiri Tahap 5: Avatar & UI")
    print("=" * 64)

    if not check_dependencies():
        sys.exit(1)

    avatar = AvatarController()
    stop_event = threading.Event()
    voice_ref: dict = {"voice": None}

    def on_toggle_mute(muted: bool) -> None:
        logger.info(f"[Callback] Status Mic sekarang: {'MUTED' if muted else 'AKTIF'}")

    def on_stop_speaking() -> None:
        logger.info("[Callback] Menghentikan playback suara...")
        v = voice_ref.get("voice")
        if v is not None:
            v.stop()
        avatar.set_mouth_open(0.0)

    def on_close() -> None:
        logger.info("[Callback] Menutup uji Tahap 5...")
        stop_event.set()
        v = voice_ref.get("voice")
        if v is not None:
            v.stop()

    app = DesktopAppWindow(
        avatar=avatar,
        on_toggle_mute=on_toggle_mute,
        on_stop_speaking=on_stop_speaking,
        on_close=on_close,
    )

    try:
        app.run(
            on_ready=lambda: run_ui_simulation(avatar, stop_event, voice_ref),
            debug=False,
        )
    except KeyboardInterrupt:
        stop_event.set()
        app.close()


if __name__ == "__main__":
    main()
