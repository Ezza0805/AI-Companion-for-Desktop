"""
tests/test_stage2_stt.py — Uji Mandiri Tahap 2: STT (LocalEar)
===============================================================
Jalankan:
    python tests/test_stage2_stt.py

Menu:
    1. Cek Mikrofon & Level Suara  → list device + VU meter real-time 3 detik
    2. Uji Transkripsi Hands-Free  → loop 3x, cetak teks + timing + RAM usage
    0. Keluar
"""

from __future__ import annotations

import sys
import os
import time
import threading
from pathlib import Path

# Pastikan root proyek ada di sys.path agar "from core.stt import LocalEar" bekerja
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Load .env sebelum apapun
from dotenv import load_dotenv
load_dotenv(dotenv_path=PROJECT_ROOT / ".env", override=False)

from loguru import logger

# Nonaktifkan log bawaan loguru (kita buat handler sendiri agar rapi)
logger.remove()
logger.add(
    sys.stderr,
    format="<green>{time:HH:mm:ss}</green> | <level>{level:<8}</level> | {message}",
    level="DEBUG",
    colorize=True,
)

# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

SEP  = "─" * 60
SEP2 = "═" * 60


def print_header(title: str) -> None:
    print(f"\n{SEP2}")
    print(f"  {title}")
    print(SEP2)


def get_ram_mb() -> float:
    """RAM proses saat ini dalam MB menggunakan psutil."""
    try:
        import psutil
        proc = psutil.Process(os.getpid())
        return proc.memory_info().rss / (1024 ** 2)
    except ImportError:
        return -1.0


def check_dependencies() -> bool:
    """Verifikasi semua dependensi kritis tersedia sebelum test dimulai."""
    missing = []
    for pkg, name in [
        ("silero_vad",    "silero-vad"),
        ("faster_whisper","faster-whisper"),
        ("sounddevice",   "sounddevice"),
        ("numpy",         "numpy"),
        ("dotenv",        "python-dotenv"),
        ("loguru",        "loguru"),
    ]:
        try:
            __import__(pkg)
        except ImportError:
            missing.append(name)

    if missing:
        print("\n[FAIL] Dependensi berikut belum terinstall di .venv:")
        for m in missing:
            print(f"       pip install {m}")
        print("\nJalankan:")
        print("  .venv\\Scripts\\activate")
        print("  pip install -r requirements.txt")
        return False
    return True


# ─────────────────────────────────────────────────────────────────────────────
# Opsi 1: Cek Mikrofon & Level Suara
# ─────────────────────────────────────────────────────────────────────────────

def run_mic_check() -> None:
    """
    - Tampilkan daftar perangkat audio input beserta indeksnya.
    - Rekam 3 detik, tampilkan VU meter ASCII real-time per 50ms.
    """
    import sounddevice as sd
    import numpy as np

    print_header("OPSI 1 — Cek Mikrofon & Level Suara")

    # --- Daftar perangkat input ---
    print("\n📋 Daftar Perangkat Audio Input:\n")
    devices = sd.query_devices()
    input_devices_found = False
    for idx, dev in enumerate(devices):
        if dev["max_input_channels"] > 0:
            default_marker = " ← DEFAULT" if idx == sd.default.device[0] else ""
            print(
                f"  [{idx:2d}] {dev['name']:<45} "
                f"Ch:{dev['max_input_channels']}  "
                f"SR:{int(dev['default_samplerate'])} Hz"
                f"{default_marker}"
            )
            input_devices_found = True

    if not input_devices_found:
        print("  [WARN] Tidak ada perangkat audio input yang ditemukan!")
        return

    # Baca MIC_DEVICE_INDEX dari .env
    mic_idx_env = int(os.environ.get("MIC_DEVICE_INDEX", "-1"))
    mic_device  = None if mic_idx_env < 0 else mic_idx_env

    print()
    if mic_device is not None:
        print(f"  Menggunakan perangkat dari .env: index [{mic_device}]")
    else:
        print("  Menggunakan perangkat INPUT DEFAULT sistem.")
    print(f"  (Ubah MIC_DEVICE_INDEX di .env untuk memilih perangkat lain)")

    # --- Rekam 3 detik + VU meter real-time ---
    DURATION    = 3.0        # detik
    SAMPLE_RATE = int(os.environ.get("AUDIO_SAMPLE_RATE", 16000))
    CHUNK       = int(os.environ.get("AUDIO_CHUNK_SIZE", 512))
    METER_WIDTH = 40         # lebar bar VU meter (karakter)

    print(f"\n🎙️  Merekam selama {DURATION} detik... (bicara atau bersuara!)\n")

    rms_values: list[float] = []
    start_time = time.perf_counter()

    try:
        with sd.InputStream(
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype="float32",
            blocksize=CHUNK,
            device=mic_device,
        ) as stream:
            while time.perf_counter() - start_time < DURATION:
                raw, _of = stream.read(CHUNK)
                chunk_mono = raw[:, 0]

                # RMS (Root Mean Square) = ukuran volume rata-rata
                rms = float(np.sqrt(np.mean(chunk_mono ** 2)))
                rms_values.append(rms)

                # Konversi ke dB (dengan floor -60 dB)
                db = 20 * np.log10(max(rms, 1e-6))
                db_clamped = max(-60.0, min(0.0, db))

                # Panjang bar proporsional terhadap dB (-60..0 → 0..METER_WIDTH)
                bar_len = int((db_clamped + 60) / 60 * METER_WIDTH)

                # Warna bar: hijau (pelan) → kuning (sedang) → merah (keras)
                if bar_len < METER_WIDTH * 0.5:
                    bar_char = "█"
                    color    = "\033[92m"   # hijau
                elif bar_len < METER_WIDTH * 0.8:
                    bar_char = "█"
                    color    = "\033[93m"   # kuning
                else:
                    bar_char = "█"
                    color    = "\033[91m"   # merah

                reset  = "\033[0m"
                bar    = color + bar_char * bar_len + reset + "░" * (METER_WIDTH - bar_len)
                elapsed = time.perf_counter() - start_time
                print(
                    f"\r  |{bar}| {db_clamped:+5.1f} dB  RMS={rms:.4f}  t={elapsed:.1f}s ",
                    end="", flush=True
                )

    except KeyboardInterrupt:
        print("\n  [INFO] Dihentikan oleh pengguna.")
    except Exception as e:
        print(f"\n  [FAIL] Error stream: {e}")
        return

    # --- Ringkasan ---
    print()
    if rms_values:
        avg_rms = float(np.mean(rms_values))
        max_rms = float(np.max(rms_values))
        avg_db  = 20 * np.log10(max(avg_rms, 1e-6))
        max_db  = 20 * np.log10(max(max_rms, 1e-6))
        print(f"\n  📊 Ringkasan {DURATION}s rekaman:")
        print(f"     RMS rata-rata : {avg_rms:.4f}  ({avg_db:+.1f} dB)")
        print(f"     RMS maksimum  : {max_rms:.4f}  ({max_db:+.1f} dB)")

        if avg_rms < 0.001:
            print("\n  ⚠️  [WARN] Level suara sangat rendah! Kemungkinan masalah:")
            print("     - Mikrofon tidak aktif / salah perangkat dipilih.")
            print("     - Izin akses mikrofon Windows diblokir.")
            print(f"     → Coba ubah MIC_DEVICE_INDEX di .env.")
        elif avg_rms < 0.01:
            print("\n  ⚠️  [WARN] Level suara rendah. Dekatkan mikrofon atau naikkan volume input.")
        else:
            print("\n  ✅ [PASS] Mikrofon menangkap suara dengan baik!")


# ─────────────────────────────────────────────────────────────────────────────
# Opsi 2: Uji Transkripsi Hands-Free (3 Percobaan)
# ─────────────────────────────────────────────────────────────────────────────

def run_transcription_test() -> None:
    """
    Muat LocalEar, lalu lakukan 3 percobaan transkripsi hands-free.
    Cetak: teks, durasi audio, waktu inferensi, pemakaian RAM.
    """
    import numpy as np

    print_header("OPSI 2 — Uji Transkripsi Hands-Free (3 Percobaan)")

    # --- Muat LocalEar ---
    print()
    ram_before = get_ram_mb()
    print(f"  RAM proses sebelum load: {ram_before:.1f} MB")

    from core.stt import LocalEar
    ear = LocalEar()

    print(f"\n  Konfigurasi LocalEar:")
    print(f"    Model         : {ear.model_size}")
    print(f"    Device        : {ear.device} ({ear.compute_type})")
    print(f"    CPU threads   : {ear.cpu_threads}")
    print(f"    VAD threshold : {ear.vad_threshold}")
    print(f"    Silence timeout: {ear.silence_timeout}s")
    print(f"    Pre-speech buf: {ear.pre_speech_sec}s ({ear._ring_size} chunks)")
    print(f"    Mic device    : {'DEFAULT' if ear.mic_device_index is None else ear.mic_device_index}")

    print(f"\n  Memuat model (mungkin download otomatis saat pertama kali)...")
    t_load = time.perf_counter()
    try:
        ear.load()
    except Exception as e:
        print(f"\n  [FAIL] Gagal memuat LocalEar: {e}")
        print("  Pastikan semua dependensi sudah terinstall di .venv.")
        return

    load_elapsed = time.perf_counter() - t_load
    ram_after_load = get_ram_mb()
    ram_delta = ram_after_load - ram_before

    print(f"\n  ✅ Model dimuat dalam {load_elapsed*1000:.0f} ms")
    print(f"     RAM setelah load : {ram_after_load:.1f} MB")
    print(f"     Delta RAM model  : +{ram_delta:.1f} MB")

    # --- 3 Percobaan Transkripsi ---
    MAX_TRIES = 3
    results   = []

    for i in range(1, MAX_TRIES + 1):
        print(f"\n{SEP}")
        print(f"  🎙️  Percobaan {i}/{MAX_TRIES}")
        print(f"  Bicara dalam Bahasa Indonesia... (otomatis berhenti saat Anda diam)")
        print(SEP)

        # Callback saat VAD pertama kali aktif
        def _on_speech_start():
            print("  [VAD] Suara terdeteksi, merekam...", flush=True)

        # stop_event demonstrasi (tidak digunakan dalam test ini)
        stop_event = threading.Event()

        t0 = time.perf_counter()
        try:
            text = ear.listen(
                language="id",
                beam_size=1,
                stop_event=stop_event,
                on_speech_start=_on_speech_start,
            )
        except KeyboardInterrupt:
            print("\n  [INFO] Percobaan dihentikan (Ctrl+C).")
            break
        except Exception as e:
            print(f"\n  [FAIL] Error saat listen(): {e}")
            import traceback
            traceback.print_exc()
            break

        total_elapsed = time.perf_counter() - t0
        ram_now = get_ram_mb()

        # Hitung durasi audio yang direkam (kasar dari total waktu - latency)
        # Waktu inferensi dipisah di transcribe(), tapi listen() tidak expose-nya.
        # Kita gunakan total waktu listen() sebagai proxy.
        print(f"\n  ┌──────────────────────────────────────────────")
        if text:
            print(f"  │ 📝 Transkripsi  : \"{text}\"")
        else:
            print(f"  │ ⚠️  Transkripsi  : (kosong — tidak ada suara / terlalu singkat)")
        print(f"  │ ⏱️  Total waktu  : {total_elapsed*1000:.0f} ms")
        print(f"  │ 💾 RAM proses   : {ram_now:.1f} MB")
        print(f"  └──────────────────────────────────────────────")

        results.append({
            "percobaan": i,
            "teks": text,
            "total_ms": total_elapsed * 1000,
            "ram_mb": ram_now,
        })

        if i < MAX_TRIES:
            print(f"\n  Siap untuk percobaan {i+1}... (tekan Enter atau langsung bicara)")
            try:
                input()
            except KeyboardInterrupt:
                print("\n  [INFO] Test dihentikan.")
                break

    # --- Ringkasan ---
    print(f"\n{SEP2}")
    print("  📊 RINGKASAN HASIL UJI TRANSKRIPSI")
    print(SEP2)
    for r in results:
        status = "✅" if r["teks"] else "⚠️ "
        print(
            f"  {status} Percobaan {r['percobaan']}: "
            f"\"{r['teks'] or '(kosong)'}\" | "
            f"{r['total_ms']:.0f}ms | "
            f"RAM {r['ram_mb']:.1f}MB"
        )

    if results:
        avg_ms  = sum(r["total_ms"] for r in results) / len(results)
        max_ram = max(r["ram_mb"] for r in results)
        print(f"\n  Rata-rata waktu total : {avg_ms:.0f} ms")
        print(f"  RAM tertinggi         : {max_ram:.1f} MB")

        success_count = sum(1 for r in results if r["teks"])
        print(f"  Percobaan berhasil    : {success_count}/{len(results)}")

        if success_count == len(results):
            print("\n  ✅ [PASS] Semua transkripsi berhasil — Tahap 2 lulus uji!")
        elif success_count > 0:
            print("\n  ⚠️  [PARTIAL] Sebagian berhasil. Periksa threshold VAD di .env.")
        else:
            print("\n  ❌ [FAIL] Tidak ada transkripsi. Periksa mikrofon (jalankan Opsi 1).")
    print()


# ─────────────────────────────────────────────────────────────────────────────
# Menu Utama
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    print()
    print(SEP2)
    print("  2D VTuber AI Assistant — Uji Mandiri Tahap 2: STT")
    print(f"  Project root: {PROJECT_ROOT}")
    print(SEP2)

    # Cek dependensi terlebih dahulu
    if not check_dependencies():
        sys.exit(1)

    while True:
        print()
        print("  Pilih opsi pengujian:")
        print("  [1] Cek Mikrofon & Level Suara (3 detik VU meter real-time)")
        print("  [2] Uji Transkripsi Hands-Free Bahasa Indonesia (loop 3x)")
        print("  [0] Keluar")
        print()

        try:
            choice = input("  Pilihan Anda [0/1/2]: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n  Keluar.")
            break

        if choice == "1":
            run_mic_check()
        elif choice == "2":
            run_transcription_test()
        elif choice == "0":
            print("\n  Sampai jumpa! 👋")
            break
        else:
            print(f"  Pilihan '{choice}' tidak valid. Masukkan 0, 1, atau 2.")


if __name__ == "__main__":
    main()
