"""
tests/test_stage3_llm.py — Uji Mandiri Tahap 3: LLM (Hybrid Gemini + Ollama)
============================================================================
Jalankan:
    python tests/test_stage3_llm.py

Menu:
    1. Uji Otomatis 5 Skenario & Latensi (Tag [emosi] per kalimat)
    2. Mode Chat Interaktif (Teks)
    0. Keluar
"""

from __future__ import annotations

import asyncio
import os
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dotenv import load_dotenv
load_dotenv(dotenv_path=PROJECT_ROOT / ".env", override=True)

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

EMOSI_ICON = {
    "netral": "😐",
    "senang": "😄",
    "malu": "😳",
    "cinta": "😍",
    "sapa": "👋",
    "pikir": "🤔",
    "sombong": "😏",
    "melet": "😛",
    "cemberut": "🥺",
    "kesal": "😤",
    "marah": "😡",
    "suram": "😞",
    "nangis": "😭",
    "kaget": "😲",
    "mimisan": "🤯",
}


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
    provider = os.environ.get("LLM_PROVIDER", "hybrid").strip().lower()
    packages = [
        ("httpx", "httpx"),
        ("pydantic", "pydantic"),
        ("dotenv", "python-dotenv"),
        ("loguru", "loguru"),
    ]
    if provider in ("hybrid", "gemini"):
        packages.append(("google.genai", "google-genai"))

    missing = []
    for pkg, name in packages:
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


def _format_segment_text(raw_text: str) -> str:
    if "||" in raw_text:
        jp, indo = raw_text.split("||", 1)
        return f"{jp.strip()}  →  {indo.strip()}"
    return raw_text.strip()


def print_response_box(
    skenario: str,
    prompt: str,
    response,
    latency_ms: float,
) -> None:
    print(f"\n  ┌{SEP[1:]}")
    print(f"  │ {skenario}")
    print(f"  │ User   : \"{prompt}\"")
    print(f"  ├{SEP[1:]}")
    for idx, seg in enumerate(response.segments, start=1):
        icon = EMOSI_ICON.get(seg.emosi, "❓")
        formatted = _format_segment_text(seg.teks)
        print(f"  │ [{idx}] {icon} [{seg.emosi}] {formatted}")
    print(f"  ├{SEP[1:]}")
    print(f"  │ ⏱  Latensi : {latency_ms:.0f} ms | Segmen: {len(response.segments)}")
    print(f"  └{SEP[1:]}")


async def preflight_check(brain) -> bool:
    provider = getattr(brain, "provider", os.environ.get("LLM_PROVIDER", "hybrid")).strip().lower()
    api_key = getattr(brain, "gemini_api_key", os.environ.get("GEMINI_API_KEY", "")).strip()
    gemini_model = getattr(brain, "gemini_model", os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")).strip()
    gemini_timeout = getattr(brain, "gemini_timeout", os.environ.get("GEMINI_TIMEOUT", "8.0"))
    ollama_url = getattr(brain, "base_url", os.environ.get("OLLAMA_BASE_URL", "http://127.0.0.1:11434"))
    ollama_model = getattr(brain, "model", os.environ.get("OLLAMA_MODEL", "jane-doe-jp"))

    print(f"\n  Konfigurasi:")
    print(f"    LLM_PROVIDER    : {provider}")
    if provider in ("hybrid", "gemini"):
        masked_key = f"{api_key[:6]}...{api_key[-4:]}" if len(api_key) > 10 else ("(terisi)" if api_key else "(KOSONG)")
        print(f"    GEMINI_MODEL    : {gemini_model} (timeout {gemini_timeout}s)")
        print(f"    GEMINI_API_KEY  : {masked_key}")
    if provider in ("hybrid", "ollama"):
        print(f"    OLLAMA_BASE_URL : {ollama_url}")
        print(f"    OLLAMA_MODEL    : {ollama_model}")
    print(f"    MAX_HISTORY     : {brain.max_history} pesan")

    gemini_ok = False
    ollama_ok = False

    # 1. Cek Gemini jika mode hybrid / gemini
    if provider in ("hybrid", "gemini"):
        print(f"\n  Mengecek koneksi ke Google AI Studio ({gemini_model})...")
        if not api_key:
            print("  ⚠️  GEMINI_API_KEY belum diisi di .env")
        else:
            try:
                from google import genai
                client = genai.Client(api_key=api_key)
                await asyncio.to_thread(client.models.get, model=gemini_model)
                gemini_ok = True
                print(f"  ✅ Gemini API UP ({gemini_model})")
            except Exception as e:
                print(f"  ⚠️  Gemini API gagal dijangkau: {e}")

    # 2. Cek Ollama jika mode hybrid / ollama
    if provider in ("hybrid", "ollama"):
        print(f"\n  Mengecek koneksi ke Ollama ({ollama_url})...")
        try:
            ollama_ok = await brain.ping()
        except Exception:
            ollama_ok = False

        if ollama_ok:
            print("  ✅ Ollama service UP")
            models = await brain.list_models()
            if models:
                print(f"  📦 Model tersedia ({len(models)}):")
                for m in models:
                    marker = " ← FALLBACK/LOKAL" if ollama_model in m else ""
                    print(f"     - {m}{marker}")
        else:
            if provider == "hybrid" and gemini_ok:
                print("  ⚠️  Ollama offline — lanjut pengujian menggunakan Gemini (tanpa fallback lokal).")
            else:
                print(f"  ❌ Ollama tidak dapat dijangkau di {ollama_url}")

    # 3. Validasi akhir sesuai provider aktif
    if provider == "gemini" and not gemini_ok:
        print("\n  ❌ [FAIL] Mode 'gemini' aktif tetapi Gemini API gagal terhubung.")
        return False
    if provider == "ollama" and not ollama_ok:
        print("\n  ❌ [FAIL] Mode 'ollama' aktif tetapi Ollama lokal tidak berjalan.")
        return False
    if provider == "hybrid" and not (gemini_ok or ollama_ok):
        print("\n  ❌ [FAIL] Baik Gemini API maupun Ollama lokal tidak dapat dijangkau.")
        return False

    return True


SCENARIOS = [
    {
        "id": "1 — Sapaan Santai",
        "prompt": "Halo, lagi ngapain nih?",
        "note": "Ekspektasi: tag [sapa]/[senang]/[melet], santai dan akrab.",
    },
    {
        "id": "2 — Godaan / Pujian",
        "prompt": "Menurutmu aku keren nggak hari ini?",
        "note": "Ekspektasi: jahil/sombong/malu.",
    },
    {
        "id": "3 — Curhat Musibah",
        "prompt": "Aku lupa nge-save file kerjaku terus laptopnya tiba-tiba mati.",
        "note": "Ekspektasi: [kaget]/[suram]/[nangis] + empati.",
    },
    {
        "id": "4 — Penjelasan Cerdas",
        "prompt": "Jelasin dong kenapa langit warnanya biru.",
        "note": "Ekspektasi: [pikir]/[netral]/[senang], lisan tanpa Markdown/emoji.",
    },
    {
        "id": "5 — Pujian Balik",
        "prompt": "Kamu lucu banget deh kalau lagi semangat kayak gini!",
        "note": "Ekspektasi: [malu]/[cinta]/[senang], bebas *...* dan emoji.",
    },
]


async def run_auto_test() -> None:
    from core.llm import CharacterBrain

    print_header("OPSI 1 — Uji Otomatis 5 Skenario & Latensi")
    brain = CharacterBrain()

    if not await preflight_check(brain):
        await brain.close()
        return

    results = []
    ram_before = get_ram_mb()

    for scenario in SCENARIOS:
        brain.clear_history()
        print(f"\n{SEP}")
        print(f"  Skenario {scenario['id']}")
        print(f"  {scenario['note']}")

        t0 = time.perf_counter()
        response = await brain.chat(scenario["prompt"])
        latency_ms = (time.perf_counter() - t0) * 1000.0

        print_response_box(scenario["id"], scenario["prompt"], response, latency_ms)
        results.append({
            "id": scenario["id"],
            "latency_ms": latency_ms,
            "emosi": response.emosi,
            "segments": len(response.segments),
            "valid": bool(response.jawaban),
        })

        if scenario != SCENARIOS[-1]:
            await asyncio.sleep(0.4)

    await brain.close()

    print(f"\n{SEP2}")
    print("  📊 RINGKASAN 5 SKENARIO")
    print(SEP2)
    for r in results:
        icon = EMOSI_ICON.get(r["emosi"], "❓")
        print(
            f"  {r['id']:<28} {icon} [{r['emosi']:<9}] "
            f"seg={r['segments']} | {r['latency_ms']:>7.0f}ms"
        )

    latencies = [r["latency_ms"] for r in results]
    ram_after = get_ram_mb()
    print(f"\n  Latensi rata-rata : {sum(latencies)/len(latencies):.0f} ms")
    if ram_after >= 0:
        print(f"  RAM proses        : {ram_after:.1f} MB (delta: +{ram_after - ram_before:.1f} MB)")


async def run_interactive_chat() -> None:
    from core.llm import CharacterBrain

    print_header("OPSI 2 — Mode Chat Interaktif")
    brain = CharacterBrain()

    if not await preflight_check(brain):
        await brain.close()
        return

    char_name = os.environ.get("CHARACTER_NAME", "Jane").strip() or "Jane"
    print(f"\n  💬 Mulai ngobrol dengan {char_name}! (ketik 'keluar' untuk berhenti, 'reset' untuk hapus history)\n")
    turn = 0
    while True:
        try:
            user_input = input(f"  [{turn + 1}] Kamu: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n  Chat selesai.")
            break

        if not user_input:
            continue
        if user_input.lower() in ("keluar", "exit", "quit", "q"):
            print(f"\n  {char_name}: [sapa] Dadah! Nanti ngobrol lagi ya!")
            break
        if user_input.lower() == "reset":
            brain.clear_history()
            turn = 0
            print("  [INFO] History direset.")
            continue

        t0 = time.perf_counter()
        response = await brain.chat(user_input)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        print(f"  {char_name}:")
        for seg in response.segments:
            icon = EMOSI_ICON.get(seg.emosi, "❓")
            formatted = _format_segment_text(seg.teks)
            print(f"    {icon} [{seg.emosi}] {formatted}")
        print(f"  {'─'*55}  ⏱ {latency_ms:.0f}ms | history: {len(brain.chat_history)}/{brain.max_history}\n")
        turn += 1

    await brain.close()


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
        print("  [1] Uji Otomatis 5 Skenario & Latensi")
        print("  [2] Mode Chat Interaktif Teks")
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