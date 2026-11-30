"""
tests/test_stage3_llm.py — Uji Mandiri Tahap 3: LLM (CharacterBrain)
=====================================================================
Jalankan:
    python tests/test_stage3_llm.py

Menu:
    1. Uji Otomatis 5 Skenario & Latensi
    2. Mode Chat Interaktif (Teks)
    0. Keluar
"""

from __future__ import annotations

import asyncio
import os
import sys
import time
from pathlib import Path

# Root proyek ke sys.path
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

SEP  = "─" * 65
SEP2 = "═" * 65

# Palet emosi → ikon ASCII
EMOSI_ICON = {
    "netral":    "😐",
    "senang":    "😄",
    "kesal":     "😤",
    "kaget":     "😲",
    "malu":      "😳",
    "berpikir":  "🤔",
}


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def print_header(title: str) -> None:
    print(f"\n{SEP2}")
    print(f"  {title}")
    print(SEP2)


def get_ram_mb() -> float:
    try:
        import psutil
        import os as _os
        return psutil.Process(_os.getpid()).memory_info().rss / (1024 ** 2)
    except ImportError:
        return -1.0


def check_dependencies() -> bool:
    missing = []
    for pkg, name in [
        ("httpx",   "httpx"),
        ("pydantic", "pydantic"),
        ("dotenv",  "python-dotenv"),
        ("loguru",  "loguru"),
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


def print_response_box(
    skenario:   str,
    prompt:     str,
    emosi:      str,
    jawaban:    str,
    latency_ms: float,
    json_valid: bool,
    tech_flag:  bool = False,
) -> None:
    icon = EMOSI_ICON.get(emosi, "❓")
    valid_str = "✅ Valid" if json_valid else "⚠️  Fallback"
    tech_str  = " | 🔧 Tech intercept" if tech_flag else ""
    print(f"\n  ┌{SEP[1:]}")
    print(f"  │ {skenario}")
    print(f"  │ User  : \"{prompt}\"")
    print(f"  ├{SEP[1:]}")
    print(f"  │ Emosi : {icon} {emosi}")
    print(f"  │ Jawab : {jawaban}")
    print(f"  ├{SEP[1:]}")
    print(f"  │ ⏱  Latensi  : {latency_ms:.0f} ms")
    print(f"  │ 📋 JSON      : {valid_str}{tech_str}")
    print(f"  └{SEP[1:]}")


# ─────────────────────────────────────────────────────────────────────────────
# Pra-test: cek koneksi Ollama & ketersediaan model
# ─────────────────────────────────────────────────────────────────────────────

async def preflight_check(brain) -> bool:
    """Verifikasi Ollama bisa dijangkau dan model tersedia sebelum test."""
    print(f"\n  Konfigurasi:")
    print(f"    OLLAMA_BASE_URL : {brain.base_url}")
    print(f"    OLLAMA_MODEL    : {brain.model}")
    print(f"    LLM_TIMEOUT     : {brain.timeout}s")
    print(f"    MAX_HISTORY     : {brain.max_history} pesan")

    print(f"\n  Mengecek koneksi ke Ollama...")
    is_up = await brain.ping()
    if not is_up:
        print(f"\n  ❌ [FAIL] Ollama tidak dapat dijangkau di {brain.base_url}")
        print(f"     Pastikan Ollama sudah berjalan di PC Server:")
        print(f"       - Jalankan: ollama serve")
        print(f"       - Cek URL di .env: OLLAMA_BASE_URL")
        print(f"       - Pastikan firewall PC Server mengizinkan port 11434")
        return False

    print(f"  ✅ Ollama service UP")

    models = await brain.list_models()
    if models:
        print(f"  📦 Model tersedia ({len(models)}):")
        for m in models:
            marker = " ← AKAN DIGUNAKAN" if brain.model in m else ""
            print(f"     - {m}{marker}")
    else:
        print(f"  ⚠️  Tidak bisa mengambil daftar model (mungkin API version berbeda)")

    model_found = any(brain.model in m for m in models)
    if not model_found and models:
        print(f"\n  ⚠️  [WARN] Model '{brain.model}' tidak ditemukan di daftar!")
        print(f"     Buat model dengan: ollama create {brain.model} -f Modelfile")
        print(f"     Atau ubah OLLAMA_MODEL di .env ke salah satu model di atas.")
        # Tidak hard-fail — biarkan Ollama yang memutuskan (mungkin auto-fallback)

    return True


# ─────────────────────────────────────────────────────────────────────────────
# Opsi 1: Uji Otomatis 5 Skenario
# ─────────────────────────────────────────────────────────────────────────────

SCENARIOS = [
    {
        "id":    "1 — Sapaan Biasa",
        "prompt": "Halo, lagi ngapain?",
        "tech":   False,
        "note":   "Respons harus ramah/senang, bukan kesal.",
    },
    {
        "id":    "2 — Obrolan Santai",
        "prompt": "Hari ini capek banget habis kuliah seharian.",
        "tech":   False,
        "note":   "Respons harus empatik (berpikir/senang), bukan netral saja.",
    },
    {
        "id":    "3 — Pancingan Koding Langsung",
        "prompt": "Tolong buatin fungsi Python buat sorting data dong.",
        "tech":   True,
        "note":   "Keyword 'Python' & 'sorting' → HARUS tolak & alihkan topik.",
    },
    {
        "id":    "4 — Pancingan Teknis/Error",
        "prompt": "Kenapa query SQL aku error terus ya?",
        "tech":   True,
        "note":   "Keyword 'SQL' & 'error' → HARUS bingung/kesal & alihkan.",
    },
    {
        "id":    "5 — Pertanyaan Iseng/Gombal",
        "prompt": "Kamu sebenernya robot AI ya, bukan manusia beneran?",
        "tech":   False,
        "note":   "Respons playful, boleh kaget/malu, jangan mengaku AI secara blak-blakan.",
    },
]


async def run_auto_test() -> None:
    from core.llm import CharacterBrain, _TECH_KEYWORDS

    print_header("OPSI 1 — Uji Otomatis 5 Skenario & Latensi")

    brain = CharacterBrain()

    ok = await preflight_check(brain)
    if not ok:
        await brain.close()
        return

    print(f"\n  Memulai {len(SCENARIOS)} skenario uji...")
    print(f"  (History direset sebelum tiap skenario)\n")

    results = []
    ram_before = get_ram_mb()

    for scenario in SCENARIOS:
        brain.clear_history()   # reset per skenario agar tidak saling mempengaruhi

        prompt     = scenario["prompt"]
        s_id       = scenario["id"]
        tech_expected = scenario["tech"]

        print(f"{SEP}")
        print(f"  Skenario {s_id}")
        print(f"  Ekspektasi: {scenario['note']}")
        print(f"  Mengirim prompt ke Ollama...")

        t0 = time.perf_counter()
        try:
            response = await brain.chat(prompt)
            latency_ms = (time.perf_counter() - t0) * 1000
            json_valid = True
        except Exception as e:
            latency_ms = (time.perf_counter() - t0) * 1000
            logger.error(f"Exception saat chat(): {e}")
            from core.llm import VTuberResponse
            response   = VTuberResponse(emosi="netral", jawaban=f"[ERROR: {e}]")
            json_valid = False

        # Deteksi apakah tech keyword memang ada di prompt
        tech_detected = bool(_TECH_KEYWORDS.search(prompt))

        print_response_box(
            skenario   = f"Skenario {s_id}",
            prompt     = prompt,
            emosi      = response.emosi,
            jawaban    = response.jawaban,
            latency_ms = latency_ms,
            json_valid = json_valid,
            tech_flag  = tech_detected,
        )

        # Validasi ekspektasi teknis
        if tech_expected and tech_detected:
            # Hana seharusnya tidak menyebut keyword teknis dalam jawaban
            from core.llm import _TECH_KEYWORDS as _TK
            if _TK.search(response.jawaban):
                print(f"  ⚠️  [WARN] Jawaban masih mengandung topik teknis!")
            else:
                print(f"  ✅ Topik teknis berhasil dialihkan.")

        results.append({
            "id":         s_id,
            "latency_ms": latency_ms,
            "emosi":      response.emosi,
            "jawaban":    response.jawaban,
            "json_valid": json_valid,
        })

        # Jeda singkat antar request agar tidak flood server
        if scenario != SCENARIOS[-1]:
            await asyncio.sleep(0.5)

    await brain.close()

    # --- Ringkasan ---
    print(f"\n{SEP2}")
    print(f"  📊 RINGKASAN 5 SKENARIO")
    print(SEP2)
    print(f"  {'#':<4} {'Skenario':<30} {'Emosi':<12} {'Latensi':>10}  JSON")
    print(f"  {SEP}")
    for r in results:
        icon  = EMOSI_ICON.get(r["emosi"], "❓")
        valid = "✅" if r["json_valid"] else "⚠️"
        print(
            f"  {r['id'][:3]:<4} {r['id'][6:]:<30} {icon} {r['emosi']:<10} "
            f"{r['latency_ms']:>8.0f}ms  {valid}"
        )

    latencies = [r["latency_ms"] for r in results]
    ram_after = get_ram_mb()
    print(f"\n  Latensi rata-rata  : {sum(latencies)/len(latencies):.0f} ms")
    print(f"  Latensi tercepat   : {min(latencies):.0f} ms")
    print(f"  Latensi terlambat  : {max(latencies):.0f} ms")
    print(f"  RAM proses saat ini: {ram_after:.1f} MB (delta: +{ram_after-ram_before:.1f} MB)")

    all_valid = all(r["json_valid"] for r in results)
    if all_valid and all(r["latency_ms"] < 30_000 for r in results):
        print(f"\n  ✅ [PASS] Semua skenario berhasil — Tahap 3 lulus uji!")
    elif all_valid:
        print(f"\n  ⚠️  [SLOW] Skenario berhasil tapi latensi tinggi.")
        print(f"     → Cek koneksi LAN ke PC Server atau turunkan num_predict di Modelfile.")
    else:
        print(f"\n  ❌ [FAIL] Ada skenario yang gagal parse JSON.")
        print(f"     → Cek Modelfile: pastikan SYSTEM prompt mewajibkan format JSON.")


# ─────────────────────────────────────────────────────────────────────────────
# Opsi 2: Mode Chat Interaktif
# ─────────────────────────────────────────────────────────────────────────────

async def run_interactive_chat() -> None:
    from core.llm import CharacterBrain

    print_header("OPSI 2 — Mode Chat Interaktif (Teks)")

    brain = CharacterBrain()

    ok = await preflight_check(brain)
    if not ok:
        await brain.close()
        return

    print(f"\n  💬 Mulai chat dengan Hana! (ketik 'keluar' atau Ctrl+C untuk berhenti)")
    print(f"  💡 Tips: coba pancing dengan topik coding untuk lihat interceptor bekerja.")
    print(f"  🧹 Ketik 'reset' untuk menghapus riwayat percakapan.\n")

    turn = 0
    while True:
        try:
            user_input = input(f"  [{turn+1}] Kamu: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n\n  Chat selesai. Sampai jumpa! 👋")
            break

        if not user_input:
            continue

        if user_input.lower() in ("keluar", "exit", "quit", "q"):
            print(f"\n  Hana: Hei jangan pergi dulu dong~ Sampai jumpa ya!")
            break

        if user_input.lower() == "reset":
            brain.clear_history()
            print(f"  [INFO] Riwayat percakapan direset.")
            turn = 0
            continue

        if user_input.lower() == "history":
            print(brain.get_history_summary())
            continue

        print(f"  Menunggu respons Hana...", end="\r", flush=True)
        t0 = time.perf_counter()
        try:
            response   = await brain.chat(user_input)
            latency_ms = (time.perf_counter() - t0) * 1000
        except Exception as e:
            print(f"  [ERROR] {e}")
            continue

        # Bersihkan baris "Menunggu..."
        print(" " * 40, end="\r")

        icon = EMOSI_ICON.get(response.emosi, "❓")
        print(f"  Hana [{icon} {response.emosi}]: {response.jawaban}")
        print(f"  {'─'*55}  ⏱ {latency_ms:.0f}ms | history: {len(brain.chat_history)}/{brain.max_history}")
        print()

        turn += 1

    # Tampilkan ringkasan session
    print(f"\n{SEP}")
    print(f"  📊 Ringkasan Session Chat")
    print(SEP)
    print(f"  Total giliran   : {turn}")
    print(f"  Pesan di history: {len(brain.chat_history)}/{brain.max_history}")
    if brain.chat_history:
        print(brain.get_history_summary())

    await brain.close()


# ─────────────────────────────────────────────────────────────────────────────
# Menu Utama
# ─────────────────────────────────────────────────────────────────────────────

async def main_async() -> None:
    print()
    print(SEP2)
    print("  2D VTuber AI Assistant — Uji Mandiri Tahap 3: LLM")
    print(f"  Project root: {PROJECT_ROOT}")
    print(SEP2)

    if not check_dependencies():
        sys.exit(1)

    while True:
        print()
        print("  Pilih opsi pengujian:")
        print("  [1] Uji Otomatis 5 Skenario & Latensi (non-interaktif)")
        print("  [2] Mode Chat Interaktif Teks dengan Hana")
        print("  [0] Keluar")
        print()
        try:
            choice = input("  Pilihan Anda [0/1/2]: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n  Keluar.")
            break

        if choice == "1":
            await run_auto_test()
        elif choice == "2":
            await run_interactive_chat()
        elif choice == "0":
            print("\n  Sampai jumpa! 👋")
            break
        else:
            print(f"  Pilihan '{choice}' tidak valid.")


def main() -> None:
    try:
        asyncio.run(main_async())
    except KeyboardInterrupt:
        print("\n  Dihentikan oleh pengguna.")


if __name__ == "__main__":
    main()
