"""
main.py — Entry Point: 2D VTuber AI Assistant
==============================================
Jalankan: python main.py
"""
import sys
import os


def check_python_version():
    """Verifikasi versi Python minimal yang dibutuhkan."""
    major, minor = sys.version_info.major, sys.version_info.minor
    if (major, minor) < (3, 13):
        print(f"[ERROR] Python 3.13+ diperlukan. Versi aktif: {sys.version}")
        sys.exit(1)
    print(f"[OK] Python {major}.{minor}.{sys.version_info.micro}")


def main():
    check_python_version()
    print("=" * 50)
    print("  2D VTuber AI Assistant — Tahap 1 (Bootstrap)")
    print("=" * 50)
    print()
    print("Pipeline komponen:")
    print("  [STT]  SileroVAD + Faster-Whisper (CPU, int8)")
    print("  [LLM]  Ollama gemma2:2b (JSON output)")
    print("  [TTS]  piper.exe (subprocess) -> RVC ONNX (GPU)")
    print("  [UI]   PyWebView / CustomTkinter (modular)")
    print()
    print("Jalankan diagnostik terlebih dahulu:")
    print("  python tests/test_stage1_env.py")
    print()
    print("[INFO] main.py belum diimplementasi penuh.")
    print("       Selesaikan Tahap 1 diagnostik sebelum lanjut ke Tahap 2.")


if __name__ == "__main__":
    main()
