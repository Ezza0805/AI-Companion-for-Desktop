"""
tests/test_stage1_env.py
========================
Skrip Diagnostik Mandiri — TAHAP 1
Verifikasi environment Python 3.13+/3.14, hardware (CPU/GPU),
dan ketersediaan dependensi inti sebelum masuk ke Tahap 2.

Jalankan:
    python tests/test_stage1_env.py

Setiap pemeriksaan akan mencetak [PASS], [WARN], atau [FAIL].
Lanjutkan ke Tahap 2 hanya jika semua item kritis [PASS].
"""

import sys
import os
import subprocess
import shutil
import importlib
import platform
import struct
import json
from pathlib import Path

# Root proyek = satu level di atas folder tests/
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# ─────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────

PASS  = "[PASS]"
WARN  = "[WARN]"
FAIL  = "[FAIL]"
INFO  = "[INFO]"
SEP   = "─" * 60


def result(status: str, message: str):
    print(f"  {status} {message}")


def section(title: str):
    print(f"\n{SEP}")
    print(f"  {title}")
    print(SEP)


# ─────────────────────────────────────────────
# 1. Python Version
# ─────────────────────────────────────────────

def check_python():
    section("1. Python Version & Environment")
    v = sys.version_info
    version_str = f"{v.major}.{v.minor}.{v.micro}"
    bits = struct.calcsize("P") * 8
    result(INFO, f"Versi aktif : Python {version_str} ({bits}-bit)")
    result(INFO, f"Executable  : {sys.executable}")
    result(INFO, f"Platform    : {platform.platform()}")

    if (v.major, v.minor) >= (3, 13):
        result(PASS, f"Python {version_str} memenuhi syarat minimum (>=3.13).")
        if (v.major, v.minor) >= (3, 14):
            result(PASS, "Python 3.14 terdeteksi — target environment terpenuhi!")
    else:
        result(FAIL, f"Python {version_str} TERLALU LAMA. Butuh Python >=3.13.")

    # Cek apakah berjalan di dalam .venv
    in_venv = (
        hasattr(sys, "real_prefix")
        or (hasattr(sys, "base_prefix") and sys.base_prefix != sys.prefix)
    )
    if in_venv:
        result(PASS, f"Virtual environment aktif: {sys.prefix}")
    else:
        result(WARN, "TIDAK berada di dalam virtual environment (.venv).")
        result(INFO, "  Disarankan: py -3.14 -m venv .venv && .venv\\Scripts\\activate")


# ─────────────────────────────────────────────
# 2. Struktur Direktori Proyek
# ─────────────────────────────────────────────

def check_project_structure():
    section("2. Struktur Direktori Proyek")

    required_dirs = [
        "bin/piper",
        "models/piper",
        "models/rvc",
        "resources/avatar",
        "resources/web",
        "core",
        "ui",
        "tests",
    ]

    required_files = [
        "main.py",
        "requirements.txt",
        "core/__init__.py",
        "ui/__init__.py",
        "tests/__init__.py",
    ]

    all_ok = True
    for d in required_dirs:
        path = PROJECT_ROOT / d
        if path.is_dir():
            result(PASS, f"Dir  exists : {d}/")
        else:
            result(FAIL, f"Dir  MISSING: {d}/")
            all_ok = False

    for f in required_files:
        path = PROJECT_ROOT / f
        if path.is_file():
            result(PASS, f"File exists : {f}")
        else:
            result(FAIL, f"File MISSING: {f}")
            all_ok = False

    # Cek binary piper.exe (opsional pada Tahap 1)
    piper_exe = PROJECT_ROOT / "bin" / "piper" / "piper.exe"
    if piper_exe.is_file():
        result(PASS, f"piper.exe   ditemukan: {piper_exe}")
    else:
        result(WARN, "piper.exe belum ada di bin/piper/ — diperlukan pada Tahap 3.")
        result(INFO, "  Download: https://github.com/rhasspy/piper/releases")

    return all_ok


# ─────────────────────────────────────────────
# 3. Hardware: CPU
# ─────────────────────────────────────────────

def check_cpu():
    section("3. Hardware — CPU")
    result(INFO, f"Mesin       : {platform.machine()}")
    result(INFO, f"Processor   : {platform.processor()}")

    try:
        import psutil
        cpu_count_logical  = psutil.cpu_count(logical=True)
        cpu_count_physical = psutil.cpu_count(logical=False)
        ram_gb = psutil.virtual_memory().total / (1024 ** 3)
        result(PASS, f"CPU Cores   : {cpu_count_physical} fisik / {cpu_count_logical} logical")
        result(PASS, f"RAM Total   : {ram_gb:.1f} GB")

        ram_avail = psutil.virtual_memory().available / (1024 ** 3)
        if ram_avail >= 4.0:
            result(PASS, f"RAM Tersedia: {ram_avail:.1f} GB (cukup untuk Whisper base + Ollama)")
        elif ram_avail >= 2.0:
            result(WARN, f"RAM Tersedia: {ram_avail:.1f} GB (mungkin ketat saat semua komponen aktif)")
        else:
            result(FAIL, f"RAM Tersedia: {ram_avail:.1f} GB — terlalu sedikit!")
    except ImportError:
        result(WARN, "psutil tidak terinstall — lewati detail CPU/RAM.")
        result(INFO, "  Install: pip install psutil")


# ─────────────────────────────────────────────
# 4. Hardware: GPU (NVIDIA)
# ─────────────────────────────────────────────

def check_gpu():
    section("4. Hardware — GPU (NVIDIA CUDA)")

    # Cek nvidia-smi
    smi_path = shutil.which("nvidia-smi")
    if smi_path:
        result(PASS, f"nvidia-smi ditemukan: {smi_path}")
        try:
            proc = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=name,driver_version,memory.total,memory.free,compute_cap",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True, text=True, timeout=10
            )
            if proc.returncode == 0:
                for line in proc.stdout.strip().splitlines():
                    parts = [p.strip() for p in line.split(",")]
                    if len(parts) >= 5:
                        gpu_name, driver, mem_total, mem_free, cc = parts[:5]
                        result(PASS, f"GPU         : {gpu_name}")
                        result(INFO, f"Driver      : {driver}")
                        result(INFO, f"VRAM Total  : {int(mem_total):,} MiB")
                        mem_free_int = int(mem_free)
                        if mem_free_int >= 3000:
                            result(PASS, f"VRAM Bebas  : {mem_free_int:,} MiB (cukup untuk RVC ONNX)")
                        elif mem_free_int >= 1500:
                            result(WARN, f"VRAM Bebas  : {mem_free_int:,} MiB (mungkin cukup untuk RVC ONNX kecil)")
                        else:
                            result(WARN, f"VRAM Bebas  : {mem_free_int:,} MiB (sempit, pertimbangkan batch size kecil)")
                        result(INFO, f"Compute Cap : {cc}")
            else:
                result(WARN, f"nvidia-smi error: {proc.stderr.strip()}")
        except Exception as e:
            result(WARN, f"Gagal query nvidia-smi: {e}")
    else:
        result(WARN, "nvidia-smi tidak ditemukan di PATH. GPU NVIDIA tidak terdeteksi.")
        result(INFO, "  RVC ONNX akan fallback ke CPU (lebih lambat).")

    # Cek onnxruntime-gpu
    try:
        import onnxruntime as ort
        providers = ort.get_available_providers()
        result(INFO, f"ONNX Runtime: v{ort.__version__}")
        if "CUDAExecutionProvider" in providers:
            result(PASS, "CUDAExecutionProvider tersedia — RVC GPU siap!")
        else:
            result(WARN, f"CUDAExecutionProvider TIDAK tersedia.")
            result(INFO, f"  Provider aktif: {providers}")
            result(INFO, "  Install: pip install onnxruntime-gpu")
    except ImportError:
        result(WARN, "onnxruntime belum terinstall.")
        result(INFO, "  Install: pip install onnxruntime-gpu")


# ─────────────────────────────────────────────
# 5. Paket Python — STT
# ─────────────────────────────────────────────

def check_package(pkg_import: str, pip_name: str, criticality: str = "critical"):
    """Coba import sebuah package, laporkan status."""
    try:
        mod = importlib.import_module(pkg_import)
        version = getattr(mod, "__version__", "?")
        result(PASS, f"{pip_name:<30} v{version}")
        return True
    except ImportError as e:
        status = FAIL if criticality == "critical" else WARN
        result(status, f"{pip_name:<30} TIDAK terinstall — {e}")
        return False


def check_stt_packages():
    section("5. Paket STT (Speech-to-Text)")
    check_package("silero_vad",     "silero-vad",     "critical")
    check_package("faster_whisper", "faster-whisper", "critical")
    check_package("sounddevice",    "sounddevice",    "critical")
    check_package("numpy",          "numpy",          "critical")


# ─────────────────────────────────────────────
# 6. Paket Python — LLM
# ─────────────────────────────────────────────

def check_llm_packages():
    section("6. Paket LLM (Hybrid: Google AI Studio & Ollama)")
    check_package("httpx",   "httpx",   "critical")
    check_package("pydantic", "pydantic", "critical")
    check_package("google.genai", "google-genai", "optional")

def check_gemini_service():
    """Cek ketersediaan SDK google-genai, GEMINI_API_KEY, dan akses model di Google AI Studio."""
    import os

    try:
        from dotenv import load_dotenv
        load_dotenv(override=False)
    except ImportError:
        pass

    provider = os.environ.get("LLM_PROVIDER", "hybrid").strip().lower()
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    gemini_model = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash-lite").strip() or "gemini-2.5-flash-lite"

    result(INFO, f"Mode LLM aktif: {provider}")

    if not api_key:
        if provider == "ollama":
            result(INFO, "GEMINI_API_KEY kosong (mode 'ollama' aktif, pengecekan dilewati).")
        else:
            result(WARN, "GEMINI_API_KEY belum diisi di .env — sistem akan fallback ke Ollama lokal.")
        return

    try:
        from google import genai
    except ImportError:
        result(WARN, "google-genai belum terinstall — jalankan: pip install google-genai")
        return

    try:
        client = genai.Client(api_key=api_key)
        model_info = client.models.get(model=gemini_model)
        display_name = getattr(model_info, "display_name", None) or gemini_model
        result(PASS, f"Gemini API UP — terhubung ke {display_name} ({gemini_model})")
    except Exception as e:
        result(WARN, f"Gagal terhubung ke Gemini API ({gemini_model}): {e}")
        if provider == "hybrid":
            result(INFO, "  Mode 'hybrid' aktif — percakapan akan otomatis fallback ke Ollama lokal.")


def check_ollama_service():
    """Cek apakah Ollama berjalan di localhost:11434."""
    try:
        import httpx
        resp = httpx.get("http://127.0.0.1:11434/api/tags", timeout=3.0)
        if resp.status_code == 200:
            data = resp.json()
            models = [m["name"] for m in data.get("models", [])]
            result(PASS, f"Ollama service UP — {len(models)} model tersedia")
            if models:
                for m in models:
                    result(INFO, f"  Model: {m}")
            # Cek khusus gemma2:2b
            has_gemma = any("gemma2:2b" in m for m in models)
            if has_gemma:
                result(PASS, "gemma2:2b sudah di-pull — siap digunakan!")
            else:
                result(WARN, "gemma2:2b belum ada. Jalankan: ollama pull gemma2:2b")
        else:
            result(WARN, f"Ollama merespons HTTP {resp.status_code}")
    except ImportError:
        result(WARN, "httpx belum terinstall — tidak dapat cek Ollama service.")
    except Exception as e:
        result(WARN, f"Ollama service TIDAK berjalan: {e}")
        result(INFO, "  Jalankan: ollama serve  (atau buka aplikasi Ollama)")


# ─────────────────────────────────────────────
# 7. Paket Python — TTS / Voice
# ─────────────────────────────────────────────

def check_tts_packages():
    section("7. Paket TTS & Voice Pipeline")

    # piper.exe via subprocess — cek binary
    piper_exe = PROJECT_ROOT / "bin" / "piper" / "piper.exe"
    if piper_exe.is_file():
        # Quick version check
        try:
            proc = subprocess.run(
                [str(piper_exe), "--version"],
                capture_output=True, text=True, timeout=5
            )
            ver = proc.stdout.strip() or proc.stderr.strip() or "?"
            result(PASS, f"{'piper.exe':<30} {ver}")
        except Exception as e:
            result(WARN, f"{'piper.exe':<30} ada tapi gagal dijalankan: {e}")
    else:
        result(WARN, f"{'piper.exe':<30} belum ada di bin/piper/")
        result(INFO, "  Download: https://github.com/rhasspy/piper/releases")

    # Piper model files
    piper_model = list((PROJECT_ROOT / "models" / "piper").glob("*.onnx"))
    if piper_model:
        for f in piper_model:
            result(PASS, f"Piper model : {f.name}")
    else:
        result(WARN, "Model Piper (.onnx) belum ada di models/piper/")
        result(INFO, "  Download: https://huggingface.co/rhasspy/piper-voices")

    # RVC ONNX model files
    rvc_models = list((PROJECT_ROOT / "models" / "rvc").glob("*.onnx"))
    if rvc_models:
        for f in rvc_models:
            result(PASS, f"RVC model   : {f.name}")
    else:
        result(WARN, "Model RVC (.onnx) belum ada di models/rvc/")
        result(INFO, "  Ekspor dari Applio/RVC ke ONNX terlebih dahulu.")

    # Python packages
    check_package("onnxruntime",  "onnxruntime-gpu", "critical")
    check_package("soundfile",    "soundfile",        "critical")
    check_package("librosa",      "librosa",          "optional")
    check_package("scipy",        "scipy",            "optional")


# ─────────────────────────────────────────────
# 8. Paket Python — UI
# ─────────────────────────────────────────────

def check_ui_packages():
    section("8. Paket UI (Avatar & Interface)")
    result(INFO, "Opsi A: PyWebView + PixiJS Live2D")
    check_package("webview",       "pywebview",     "optional")
    result(INFO, "Opsi B: CustomTkinter + VTube Studio")
    check_package("customtkinter", "customtkinter", "optional")
    check_package("PIL",           "Pillow",        "optional")


# ─────────────────────────────────────────────
# 9. Utilities
# ─────────────────────────────────────────────

def check_utility_packages():
    section("9. Paket Utilitas")
    check_package("dotenv",  "python-dotenv", "optional")
    check_package("loguru",  "loguru",        "optional")
    check_package("psutil",  "psutil",        "optional")


# ─────────────────────────────────────────────
# 10. Ringkasan & Rekomendasi
# ─────────────────────────────────────────────

def print_summary():
    section("10. Ringkasan & Langkah Selanjutnya")
    print(f"""
  Spesifikasi Hardware Terdeteksi:
    CPU   : {platform.processor() or platform.machine()}
    OS    : {platform.platform()}
    Python: {sys.version.split()[0]}

  Langkah Lanjutan:

  [A] Install Python 3.14 (jika belum):
      Unduh dari https://www.python.org/downloads/
      Pastikan centang "Add Python to PATH"

  [B] Buat .venv dengan Python 3.14:
      py -3.14 -m venv .venv
      .venv\\Scripts\\activate

  [C] Install dependensi:
      pip install -r requirements.txt

  [D] Jalankan Ollama & pull model:
      ollama serve
      ollama pull gemma2:2b

  [E] Download binary piper.exe:
      https://github.com/rhasspy/piper/releases
      Ekstrak ke bin\\piper\\

  [F] Download model suara Piper (Bahasa Indonesia):
      https://huggingface.co/rhasspy/piper-voices
      File: id_ID-news_tts-medium.onnx + .onnx.json
      Simpan ke models\\piper\\

  [G] Ekspor model RVC v2 karakter ke ONNX:
      Gunakan Applio atau tools RVC lainnya
      Simpan ke models\\rvc\\

  Jika semua item kritis di atas [PASS], lanjutkan ke Tahap 2:
      -> Implementasi core/stt.py (SileroVAD + Faster-Whisper)
""")


# ─────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────

if __name__ == "__main__":
    print()
    print("=" * 60)
    print("  2D VTuber AI Assistant — Diagnostik Tahap 1")
    print("=" * 60)
    print(f"  Project root: {PROJECT_ROOT}")

    check_python()
    check_project_structure()
    check_cpu()
    check_gpu()
    check_stt_packages()
    check_llm_packages()
    check_gemini_service()
    check_ollama_service()
    check_tts_packages()
    check_ui_packages()
    check_utility_packages()
    print_summary()

    print("=" * 60)
    print("  Diagnostik selesai. Periksa item [FAIL] dan [WARN] di atas.")
    print("=" * 60)
    print()
