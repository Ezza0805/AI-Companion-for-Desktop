"""
tests/test_stage4_voice.py — Uji Mandiri Tahap 4: Voice Pipeline
=================================================================
Jalankan:
    python tests/test_stage4_voice.py

Menu:
    1. Uji Dasar Piper TTS (CPU Only)
    2. Uji Full Pipeline (Piper CPU + RVC ONNX GPU)
    3. Uji Ketik Teks Interaktif
    0. Keluar
"""

from __future__ import annotations

import os
import sys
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

SEP = "─" * 65
SEP2 = "═" * 65


def print_header(title: str) -> None:
    print(f"\n{SEP2}")
    print(f"  {title}")
    print(SEP2)


def get_ram_mb() -> float:
    try:
        import psutil
        return psutil.Process(os.getpid()).memory_info().rss / (1024 ** 2)
    except ImportError:
        return -1.0


def check_dependencies() -> bool:
    missing = []
    for pkg, name in [
        ("onnxruntime", "onnxruntime-gpu"),
        ("numpy", "numpy"),
        ("scipy", "scipy"),
        ("sounddevice", "sounddevice"),
        ("soundfile", "soundfile"),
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


def check_piper_assets(voice) -> bool:
    """Pastikan binary piper.exe dan model .onnx Bahasa Indonesia tersedia."""
    ok = True
    if not voice.piper_exe_path.is_file():
        print(f"\n  ❌ [FAIL] piper.exe tidak ditemukan di: {voice.piper_exe_path}")
        print("     Download dari: https://github.com/rhasspy/piper/releases")
        ok = False
    else:
        print(f"  ✅ piper.exe   : {voice.piper_exe_path}")

    if not voice.piper_model_path.is_file():
        print(f"  ❌ [FAIL] Model Piper tidak ditemukan di: {voice.piper_model_path}")
        print("     Download id_ID-news_tts-medium.onnx & .onnx.json ke models/piper/")
        ok = False
    else:
        print(f"  ✅ Piper model : {voice.piper_model_path} ({voice.piper_sample_rate} Hz)")

    return ok


def _print_rms_bar(rms: float) -> None:
    """Callback ringan untuk visualisasi RMS lip-sync di terminal."""
    level = min(20, int(rms * 80))
    bar = "█" * level + "░" * (20 - level)
    print(f"\r  🔊 Lip-Sync RMS [{bar}] {rms:.3f}", end="", flush=True)


# ─────────────────────────────────────────────────────────────────────────────
# Opsi 1: Uji Dasar Piper TTS (CPU Only)
# ─────────────────────────────────────────────────────────────────────────────

def run_piper_only_test() -> None:
    from core.voice import AnimeVoicePipeline

    print_header("OPSI 1 — Uji Dasar Piper TTS (CPU Only)")

    voice = AnimeVoicePipeline()
    # Paksa mode Piper-only untuk Opsi 1
    voice.use_rvc = False

    if not check_piper_assets(voice):
        return

    voice.load()

    sentences = [
        "Halo! Aku Hana, hari ini cuacanya cerah banget ya buat jalan-jalan!",
        "Eh kamu udah makan belum? Jangan lupa istirahat dulu dong biar nggak capek.",
    ]

    for idx, text in enumerate(sentences, start=1):
        print(f"\n{SEP}")
        print(f"  Kalimat {idx}/{len(sentences)}: \"{text}\"")
        try:
            audio, sr, metrics = voice.synthesize(text)
            print(f"  ⏱️  Latensi sintesis Piper : {metrics.piper_ms:.1f} ms")
            print(f"  🎵 Sample rate / Durasi    : {sr} Hz / {metrics.audio_duration_sec:.2f} detik")
            print("  ▶️  Memutar audio...")
            voice.play_audio(audio, sr, on_amplitude=_print_rms_bar)
            print()
        except Exception as e:
            print(f"\n  ❌ [FAIL] Gagal menjalankan Piper TTS: {e}")
            return

    print(f"\n  ✅ [PASS] Uji dasar Piper TTS selesai! RAM: {get_ram_mb():.1f} MB")


# ─────────────────────────────────────────────────────────────────────────────
# Opsi 2: Uji Full Pipeline (Piper CPU + RVC ONNX GPU)
# ─────────────────────────────────────────────────────────────────────────────

def run_full_pipeline_test() -> None:
    import onnxruntime as ort
    from core.voice import AnimeVoicePipeline

    print_header("OPSI 2 — Uji Full Pipeline (Piper CPU + RVC ONNX GPU)")

    # Cek ketersediaan provider ONNX Runtime
    providers = ort.get_available_providers()
    print(f"\n  ONNX Runtime v{ort.__version__}")
    print(f"  Available Providers: {providers}")
    if "CUDAExecutionProvider" in providers:
        print("  ✅ CUDAExecutionProvider terdeteksi (siap akselerasi RTX 3050).")
    else:
        print("  ⚠️  CUDAExecutionProvider TIDAK terdeteksi! RVC akan berjalan di CPU.")
        print("     Pastikan onnxruntime-gpu + CUDA 12 / cuDNN sudah terkonfigurasi.")

    voice = AnimeVoicePipeline()
    # Untuk Opsi 2, aktifkan flag RVC agar menguji mekanisme load/konversi & fallback
    voice.use_rvc = True

    if not check_piper_assets(voice):
        return

    print(f"\n  Path RVC Model  : {voice.rvc_model_path} ({'Ada' if voice.rvc_model_path.is_file() else 'Belum ada'})")
    print(f"  Path HuBERT     : {voice.rvc_hubert_path} ({'Ada' if voice.rvc_hubert_path.is_file() else 'Belum ada'})")
    print(f"  Path RMVPE      : {voice.rvc_rmvpe_path} ({'Ada' if voice.rvc_rmvpe_path.is_file() else 'Belum ada'})")
    print(f"  Pitch Shift     : {voice.pitch_shift:+g} semitone")

    voice.load()
    print(f"  Status RVC      : {'AKTIF' if voice.rvc_ready else 'FALLBACK (Piper-Only)'}")
    print(f"  Active Provider : {voice.active_provider}")

    test_sentence = "Wah seru banget ceritanya! Eh ngomong-ngomong, nanti sore mau beli matcha bareng nggak?"
    print(f"\n{SEP}")
    print(f"  Teks Uji: \"{test_sentence}\"")

    try:
        audio, sr, metrics = voice.synthesize(test_sentence)
    except Exception as e:
        print(f"\n  ❌ [FAIL] Error sintesis pipeline: {e}")
        return

    print(f"\n  ┌{SEP[1:]}")
    print(f"  │ ⏱️  Waktu Piper (CPU)     : {metrics.piper_ms:>8.1f} ms")
    print(f"  │ ⏱️  Waktu RVC (ONNX)      : {metrics.rvc_ms:>8.1f} ms")
    print(f"  │ ⏱️  Total Latensi Pre-Out : {metrics.total_ms:>8.1f} ms")
    print(f"  │ 🚀 Provider Aktif        : {metrics.rvc_provider}")
    print(f"  │ 🎵 Output Audio          : {sr} Hz | {metrics.audio_duration_sec:.2f} detik")
    print(f"  │ 💾 RAM Proses            : {get_ram_mb():.1f} MB")
    print(f"  └{SEP[1:]}")

    print("\n  ▶️  Memutar audio hasil pipeline...")
    voice.play_audio(audio, sr, on_amplitude=_print_rms_bar)
    print("\n\n  ✅ Uji Full Pipeline selesai!")


# ─────────────────────────────────────────────────────────────────────────────
# Opsi 3: Uji Ketik Teks Interaktif
# ─────────────────────────────────────────────────────────────────────────────

def run_interactive_tts() -> None:
    from core.voice import AnimeVoicePipeline

    print_header("OPSI 3 — Uji Ketik Teks Interaktif")

    voice = AnimeVoicePipeline()
    if not check_piper_assets(voice):
        return

    voice.load()
    print(f"\n  Mode aktif      : {'Piper + RVC (' + voice.active_provider + ')' if voice.rvc_ready else 'Piper-Only'}")
    print(f"  Length scale    : {voice.length_scale}")
    print(f"  Output device   : {voice.output_device if voice.output_device is not None else 'DEFAULT'}")
    print("\n  Ketik kalimat Bahasa Indonesia lalu tekan Enter untuk mendengarkan.")
    print("  Ketik 'keluar' atau Ctrl+C untuk kembali ke menu.\n")

    while True:
        try:
            text = input("  Teks > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n  Kembali ke menu.")
            break

        if not text:
            continue
        if text.lower() in ("keluar", "exit", "quit", "q"):
            break

        try:
            audio, sr, metrics = voice.synthesize(text)
            print(
                f"  [Piper: {metrics.piper_ms:.0f}ms | "
                f"RVC: {metrics.rvc_ms:.0f}ms | "
                f"Total: {metrics.total_ms:.0f}ms | "
                f"Durasi: {metrics.audio_duration_sec:.2f}s]"
            )
            voice.play_audio(audio, sr, on_amplitude=_print_rms_bar)
            print("\n")
        except KeyboardInterrupt:
            voice.stop()
            print("\n  [STOP] Playback diinterupsi.\n")
        except Exception as e:
            print(f"\n  ❌ [ERROR] {e}\n")


# ─────────────────────────────────────────────────────────────────────────────
# Menu Utama
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    print()
    print(SEP2)
    print("  2D VTuber AI Assistant — Uji Mandiri Tahap 4: Voice Pipeline")
    print(f"  Project root: {PROJECT_ROOT}")
    print(SEP2)

    if not check_dependencies():
        sys.exit(1)

    while True:
        print()
        print("  Pilih opsi pengujian:")
        print("  [1] Uji Dasar Piper TTS (CPU Only)")
        print("  [2] Uji Full Pipeline (Piper CPU + RVC ONNX GPU)")
        print("  [3] Uji Ketik Teks Interaktif")
        print("  [0] Keluar")
        print()

        try:
            choice = input("  Pilihan Anda [0/1/2/3]: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n  Keluar.")
            break

        if choice == "1":
            run_piper_only_test()
        elif choice == "2":
            run_full_pipeline_test()
        elif choice == "3":
            run_interactive_tts()
        elif choice == "0":
            print("\n  Sampai jumpa! 👋")
            break
        else:
            print(f"  Pilihan '{choice}' tidak valid. Masukkan 0, 1, 2, atau 3.")


if __name__ == "__main__":
    main()
