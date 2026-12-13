"""
build_exe.py — Packaging Aplikasi Mandiri `.exe` (PyInstaller mode `--onedir`)
=============================================================================
Membungkus Jian VTuber AI Assistant menjadi aplikasi desktop `.exe` mandiri:

    python build_exe.py                 # build penuh
    python build_exe.py --clean         # hapus build/ & dist/ dulu
    python build_exe.py --no-run        # hanya tampilkan argumen, jangan build

Konfigurasi build (PyInstaller):
    --onedir                     (BUKAN --onefile -> startup instan, tanpa ekstraksi ulang)
    --noconsole                  (tanpa jendela konsol hitam; aplikasi GUI pywebview)
    --name "Jian-VTuber-Assistant"
    main.py                      (entry point; sudah memakai core.paths.get_base_dir())
    --add-data "resources/web;resources/web"   (salin aset web; kecualikan .bak & aset mentah besar)

Setelah PyInstaller selesai, skrip menyalin ke `dist/Jian-VTuber-Assistant/`:
    - `.env.example` (dan `.env` awal bila belum ada)
    - `config/character_profiles.json` (profil Jane Doe / Midori)
    - struktur folder KOSONG: `bin/piper/`, `models/piper/`, `models/gpt_sovits/`,
      `models/rvc/`, `resources/web/models/Jane-Doe/`, `resources/web/models/midori/`
    - `README_DEPLOY.txt` (panduan singkat penempatan aset eksternal)
dan membersihkan file `*.bak` yang mungkin ikut tersalin.

Resolusi path runtime `.exe`: `core.paths.get_base_dir()`
    `Path(sys.executable).parent` saat `sys.frozen`, selain itu root proyek.
    Folder `resources/`, `models/`, `bin/`, `.env` dicari di samping `.exe`.

Catatan model: `models/*` & `bin/piper` TIDAK di-*bundle* (terlalu besar);
pengguna menempatkan aset eksternal secara manual (lihat README_DEPLOY.txt).
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# Konstanta
# ---------------------------------------------------------------------------

APP_NAME = "Jian-VTuber-Assistant"
ENTRY_POINT = "main.py"

PROJECT_ROOT = Path(__file__).resolve().parent

RESOURCES_WEB = PROJECT_ROOT / "resources" / "web"
CONFIG_DIR = PROJECT_ROOT / "config"
CHARACTER_PROFILES = CONFIG_DIR / "character_profiles.json"
ENV_EXAMPLE = PROJECT_ROOT / ".env.example"

DIST_DIR = PROJECT_ROOT / "dist"
BUILD_DIR = PROJECT_ROOT / "build"
WORK_DIR = BUILD_DIR / "pyinstaller"
SPEC_DIR = BUILD_DIR

OUTPUT_DIR = DIST_DIR / APP_NAME

# Folder kosong yang dibuat di output `dist/<app>/`
EMPTY_DIRS = (
    "bin/piper",
    "models/piper",               # NOTE: `models/piper/`, NOT `model/piper/`
    "models/gpt_sovits",          # GPT-SoVITS reference audio (+ any local assets)
    "models/rvc",
    "resources/web/models/Jane-Doe",
    "resources/web/models/midori",
    "data",                       # Tahap 7: memori SQLite (companion_memory.db dibuat runtime)
    "config",                     # profil karakter (character_profiles.json)
)

# Ekstensi "aset mentah besar" & cadangan yang TIDAK ikut dibungkus.
# Catatan: `.moc3`/`.model3.json`/`.exp3.json`/`.motion3.json`/`.png` Live2D
# TIDAK dikecualikan (dibutuhkan renderer); model Piper/RVC tidak berada di
# resources/web & ditempatkan terpisah oleh pengguna (bin/, models/).
RAW_EXCLUDE_SUFFIXES = {
    ".bak", ".orig", ".old", ".tmp", ".temp", ".backup",
    ".psd", ".psb", ".xcf", ".kra", ".clip", ".ai", ".svgz",
    ".zip", ".7z", ".rar", ".tar", ".gz", ".xz",
    ".mov", ".mp4", ".avi", ".mkv", ".flv",
    ".wav", ".mp3", ".flac", ".ogg", ".aif", ".aiff",
    ".blend", ".fbx", ".max", ".ma",
}
EXCLUDE_SUFFIXES = {".bak"} | RAW_EXCLUDE_SUFFIXES

# `add-data` separator per-OS: Windows ';', POSIX ':'
DATA_SEP = ";" if os.name == "nt" else ":"

# ---------------------------------------------------------------------------
# README_DEPLOY.txt
# ---------------------------------------------------------------------------

README_DEPLOY = f"""\
================================================================================
 Jane Doe VTuber AI Assistant — Panduan Deploy `.exe` (PyInstaller --onedir)
================================================================================

Struktur hasil build (folder ini):

  {APP_NAME}/
    {APP_NAME}.exe          <- jalankan ini (main thread UI pywebview / WebView2)
    _internal/              <- modul Python & dependency PyInstaller
    resources/web/          <- aset avatar Live2D + halaman Mini-HUD (sudah disertakan)
    resources/web/models/Jane-Doe/  <- model Live2D utama Jane Doe (.model3.json + .moc3 + textures)
    resources/web/models/midori/    <- model Live2D Midori (parameter_blend; tanpa exp3/motion3)
    config/                 <- character_profiles.json (profil karakter terpadu)
    bin/piper/              <- LETAKKAN `piper.exe` (+ DLL) di sini (kosong)
    models/piper/           <- LETAKKAN `id_ID-news_tts-medium.onnx` + `.onnx.json` (kosong)
    models/gpt_sovits/      <- LETAKKAN audio referensi GPT-SoVITS (mis. jane_doe_ref.wav)
    models/rvc/             <- LETAKKAN model RVC `karakter.onnx`, `hubert_base.onnx`,
                                `rmvpe.onnx` di sini (kosong; opsional bila USE_RVC=false)
    .env                    <- salin dari `.env.example`, sesuaikan; dicari di SAMPING `.exe`
    .env.example            <- template konfigurasi

Resolusi path runtime (core/paths.py `get_base_dir()`):
  Saat berjalan sebagai `.exe` (PyInstaller `sys.frozen`), base dir =
  `Path(sys.executable).parent` — folder ini. Folder `resources/`, `models/`,
  `bin/`, dan `.env` dicari di sini, BUKAN di dalam `_internal/`.
  Saat berjalan sebagai skrip Python, base dir = root proyek.

Langkah minimal:

  1. Pasang Microsoft Edge WebView2 Runtime (Windows) untuk pywebview.
  2. Ollama aktif di PC Server / lokal; `ollama create jane-doe-jp -f Modelfile`
     lalu set `OLLAMA_BASE_URL` & `OLLAMA_MODEL` di `.env`.
     (Jika Ollama mati, Jane Doe memakai respons fallback terstruktur.)
  3. Unduh Piper: https://github.com/rhasspy/piper/releases
     - letakkan `piper.exe` (+ DLL) -> `bin/piper/`
     - model suara Bahasa Indonesia `id_ID-news_tts-medium.onnx` + `.onnx.json`
       -> `models/piper/`
     Set `PIPER_EXE_PATH=bin/piper/piper.exe`,
         `PIPER_MODEL_PATH=models/piper/id_ID-news_tts-medium.onnx`.
  4. (Opsional RVC anime voice) set `USE_RVC=true` + letakkan
       `karakter.onnx`, `hubert_base.onnx`, `rmvpe.onnx` -> `models/rvc/`
     dan pasang CUDA 12 + cuDNN untuk `onnxruntime-gpu`. Fallback otomatis ke Piper.
  5. Model Live2D: `resources/web/models/Jane-Doe/` sudah disertakan (Jane Doe).
     Untuk Midori, letakkan `midori.model3.json` + `.moc3` + `physics3/cdi3`
     -> `resources/web/models/midori/` (mode parameter_blend, tanpa exp3/motion3).
     Pilih karakter dari sidebar Settings atau set `CHARACTER_PROFILE=jane-doe|midori`.
     AVATAR_MODEL_PATH opsional; jika kosong, profil karakter menentukan model.
     (Tanpa model, aplikasi memakai avatar animasi 2D fallback.)
  6. Salin `.env.example` -> `.env`, sesuaikan `MAX_HISTORY_TURNS`,
     `ENABLE_VOICE_BARGE_IN`, `VAD_THRESHOLD`, dll.
  7. Jalankan `{APP_NAME}.exe`. Mini-HUD: `Mendengarkan...`/`Berpikir...`/`Bicara...`,
     `Stop Suara`, `Mic Aktif`/`Mic Muted`, `Siap`.

Interupsi (barge-in):
  - Tombol HUD `Stop Suara` -> potong ucapan seketika (interrupt_event + sd.stop()).
  - Opsional `ENABLE_VOICE_BARGE_IN=true` -> bicara saat Jane Doe berbicara untuk menginterupsi.

Kebutuhan sistem: Windows 10/11, WebView2, (GPU NVIDIA + CUDA 12 untuk RVC, opsional).
Generated by build_exe.py.
"""


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _add_data_spec(src: Path, dest: str) -> str:
    """Format satu pasangan `src;dest` (`;` Windows / `:` POSIX)."""
    return f"{src}{DATA_SEP}{dest}"


def _make_filtered_web_copy(src: Path, tmp_dst: Path) -> Path:
    """
    Salin `resources/web` ke `tmp_dst` sambil MENGECUALIKAN file `.bak` & aset
    mentah besar. Kembalikan folder hasil copy untuk `--add-data`.
    """
    if tmp_dst.exists():
        shutil.rmtree(tmp_dst, ignore_errors=True)
    tmp_dst.mkdir(parents=True, exist_ok=True)

    if not src.is_dir():
        print(f"[WARN] {src} tidak ditemukan; membungkus folder kosong.")
        return tmp_dst

    for item in src.rglob("*"):
        rel = item.relative_to(src)
        target = tmp_dst / rel
        if item.is_dir():
            target.mkdir(parents=True, exist_ok=True)
            continue
        if item.suffix.lower() in EXCLUDE_SUFFIXES:
            print(f"  [skip asset] {rel}")
            continue
        # nama file .bak / .backup
        if any(item.name.lower().endswith(ext) for ext in (".bak", ".backup", ".orig")):
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(item, target)
    return tmp_dst


def _remove_bak_files(root: Path) -> None:
    """Buang file `*.bak`/`*.backup`/`*.orig` di tree output."""
    if not root.is_dir():
        return
    for p in root.rglob("*"):
        if p.is_file() and (p.suffix.lower() in {".bak", ".backup", ".orig"}):
            try:
                p.unlink()
            except OSError:
                pass


def _ensure_empty_dirs(out: Path) -> None:
    for d in EMPTY_DIRS:
        (out / d).mkdir(parents=True, exist_ok=True)
        # tandai folder kosong (tidak dilacak Git) + mudah ditemukan
        gitkeep = out / d / ".gitkeep"
        if not any((out / d).iterdir()):
            try:
                gitkeep.write_text("", encoding="utf-8")
            except OSError:
                pass
        # bila PyInstaller menaruh file, jangan hapus; folder tetap ada.


def _ensure_gitkeep_in_empty(out: Path) -> None:
    for d in EMPTY_DIRS:
        target = out / d
        target.mkdir(parents=True, exist_ok=True)
        # Jika folder benar-benar kosong (tak ada aset eksternal), beri .gitkeep
        try:
            has_files = any(target.iterdir())
        except OSError:
            has_files = False
        if not has_files:
            (target / ".gitkeep").write_text("", encoding="utf-8")


def _copy_env_example(out: Path) -> None:
    if ENV_EXAMPLE.is_file():
        shutil.copy2(ENV_EXAMPLE, out / ".env.example")
    else:
        (out / ".env.example").write_text("# salin menjadi .env\n", encoding="utf-8")
    # Provide a ready-to-edit `.env` without overwriting an existing user config.
    env_dst = out / ".env"
    if not env_dst.exists():
        if ENV_EXAMPLE.is_file():
            shutil.copy2(ENV_EXAMPLE, env_dst)
        else:
            env_dst.write_text("# konfigurasi\n", encoding="utf-8")


def _copy_character_profiles(out: Path) -> None:
    """Copy `config/character_profiles.json` beside the `.exe` (runtime config)."""
    dst = out / "config" / "character_profiles.json"
    dst.parent.mkdir(parents=True, exist_ok=True)
    if CHARACTER_PROFILES.is_file():
        shutil.copy2(CHARACTER_PROFILES, dst)
    elif not dst.exists():
        dst.write_text('{"default": "jane-doe", "profiles": {}}\n', encoding="utf-8")


def _copy_local_piper_models(out: Path) -> None:
    """
    Copy `models/piper/piper_state.json`, local ONNX voices, `.onnx.json`, and
    any Kokoro/Piper local data shipped beside the source project, if present.

    Large model files are optional; empty `models/piper/` folders are still created.
    Source `.env` secrets are never copied; `.env.example` is provided instead,
    while `.env` is created only when missing (for first run).
    """
    src_dir = PROJECT_ROOT / "models" / "piper"
    dst_dir = out / "models" / "piper"
    dst_dir.mkdir(parents=True, exist_ok=True)
    if not src_dir.is_dir():
        return

    for item in src_dir.rglob("*"):
        if not item.is_file():
            continue
        name = item.name
        lower = name.lower()
        rel = item.relative_to(src_dir)
        target = dst_dir / rel

        # State + Piper/Kokoro local model payloads. (No secrets in models/piper.)
        keep = (
            lower == "piper_state.json"
            or lower.endswith(".onnx")
            or lower.endswith(".onnx.json")
            or lower.endswith(".json") and lower.startswith("kokoro")
            or lower in ("voices-v1.0.bin", "kokoro-v1.0.int8.onnx", "kokoro-v1.0.onnx")
            or lower.endswith(".bin") and "kokoro" in lower
            or lower.endswith(".bin") and lower == "voices-v1.0.bin"
        )
        if not keep:
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            shutil.copy2(item, target)
        except OSError as exc:
            print(f"[WARN] Gagal menyalin {rel}: {exc}")

    state_dst = dst_dir / "piper_state.json"
    if not state_dst.exists():
        try:
            state_dst.write_text("{\n  \"selected_model\": \"\"\n}\n", encoding="utf-8")
        except OSError:
            pass


def _write_readme_deploy(out: Path) -> None:
    (out / "README_DEPLOY.txt").write_text(README_DEPLOY, encoding="utf-8")


def _publish_web_assets(out: Path) -> None:
    """
    Salin `resources/web` (terfilter) ke `<out>/resources/web` di samping `.exe`.

    PyInstaller `--onedir` menaruh `--add-data` di dalam `_internal/`; runtime
    `core.paths.get_base_dir()` = `sys.executable.parent`. Salinan ini memastikan
    `resources/web` (termasuk `models/Jane-Doe/` & `models/midori/`) ditemukan di
    `<base>/resources/web`. Pencarian `sys._MEIPASS`/`_internal` tetap ada sebagai fallback.
    """
    web_src = out / "_internal" / "resources" / "web"
    if not web_src.is_dir():
        web_src = BUILD_DIR / "_web_filtered"
    web_dst = out / "resources" / "web"
    web_dst.mkdir(parents=True, exist_ok=True)

    if web_src.is_dir():
        for item in web_src.rglob("*"):
            rel = item.relative_to(web_src)
            target = web_dst / rel
            if item.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            if item.suffix.lower() in EXCLUDE_SUFFIXES:
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists():
                shutil.copy2(item, target)

    _remove_bak_files(web_dst)


def _clean() -> None:
    for d in (DIST_DIR, BUILD_DIR):
        if d.exists():
            shutil.rmtree(d, ignore_errors=True)
            print(f"[clean] hapus {d}")


# ---------------------------------------------------------------------------
# Build
# ---------------------------------------------------------------------------

def build_pyinstaller_args(web_src: Path) -> list[str]:
    """Susun argumen CLI PyInstaller."""
    args = [
        str(PROJECT_ROOT / ENTRY_POINT),
        "--onedir",                         # mode onedir (startup instan)
        "--noconsole",                      # tanpa konsol
        "--name", APP_NAME,
        "--distpath", str(DIST_DIR),
        "--workpath", str(WORK_DIR),
        "--specpath", str(SPEC_DIR),
        "--clean",
        "--noconfirm",
        # sertakan aset web (sudah difilter .bak + aset mentah besar)
        "--add-data", _add_data_spec(web_src, "resources/web"),
    ]
    if CONFIG_DIR.is_dir():
        args += ["--add-data", _add_data_spec(CONFIG_DIR, "config")]

    # Bantu PyInstaller menemukan hidden imports umum & modul dinamis.
    for hidden in (
        # ---- Core ----
        "core", "core.paths", "core.llm", "core.stt", "core.voice", "core.avatar",
        "core.memory", "core.vision", "core.piper_engine", "core.character_profiles",
        # ---- UI ----
        "ui", "ui.app_window", "ui.tray", "ui.hotkeys",
        # ---- PyWebView ----
        "webview", "webview.platforms", "webview.platforms.edgechromium", "webview.platforms.cef",
        "webview.platforms.qt", "webview.platforms.gtk", "webview.platforms.cocoa",
        # ---- Audio / DSP ----
        "sounddevice", "soundfile", "scipy", "scipy.signal", "scipy._lib",
        "numpy", "kokoro_onnx", "onnxruntime", "onnxruntime.capi",
        # ---- STT / Local TTS ----
        "faster_whisper", "faster_whisper.transcribe", "ctranslate2",
        "silero_vad", "silero_vad.data", "silero_vad.model", "silero_vad.utils_vad",
        # ---- Piper / Kokoro dynamic TTS ----
        "piper", "piper_tts", "piper_tts.voice",
        # ---- LLM / Validation / Config / Logging ----
        "httpx", "pydantic", "pydantic.deprecated", "pydantic.deprecated.decorator",
        "pydantic_core", "dotenv", "loguru",
        # Hybrid LLM: Google AI Studio (google-genai)
        "google", "google.genai", "google.genai.types", "google.genai.models",
        "google.genai.errors", "google.genai.chats", "google.genai.files",
        # ---- Companion UX ----
        "pystray", "PIL", "PIL.Image", "PIL.ImageDraw", "PIL.ImageGrab",
        "PIL.ImageOps", "PIL.ImageTk", "mss", "sqlite3",
    ):
        args += ["--hidden-import", hidden]

    # Full package bundling: data files + native DLLs + dynamically loaded modules.
    for package in (
        "kokoro_onnx",
        "onnxruntime",
        "webview",
        "sounddevice",
        "soundfile",
        "scipy",
        "scipy.signal",
        "faster_whisper",
        "silero_vad",
        "sounddevice",  # harmless duplicate guard for clarity
        # PortAudio/PortMidi/libsndfile etc. shipped by sounddevice/soundfile wheels.
        # pydantic / dotenv / loguru / google.genai are source-only; hidden imports
        # above are sufficient, collect_all adds no harm if present.
        "pydantic",
        "dotenv",
        "loguru",
        "google.genai",
        "mss",
        "PIL",
        "pystray",
    ):
        args += ["--collect-all", package]

    return args


def run_build(clean: bool = False, no_run: bool = False) -> int:
    print("=" * 72)
    print(f"  Building {APP_NAME}.exe  (PyInstaller --onedir --noconsole)")
    print("=" * 72)

    if clean:
        _clean()

    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    DIST_DIR.mkdir(parents=True, exist_ok=True)

    # Folder web terfilter (eksluksi .bak + aset mentah besar)
    filtered_web = BUILD_DIR / "_web_filtered"
    web_src = _make_filtered_web_copy(RESOURCES_WEB, filtered_web)

    args = build_pyinstaller_args(web_src)

    print("\n[PyInstaller args]")
    for a in args:
        print(f"   {a}")

    if no_run:
        print("\n--no-run: tidak menjalankan PyInstaller.")
        return 0

    try:
        import PyInstaller.__main__ as pyinstaller_main
    except ImportError:
        print("\n[ERROR] PyInstaller belum terinstall. Jalankan: pip install pyinstaller")
        return 2

    pyinstaller_main.run(args)

    # ---- Pasca-build: struktur folder + aset + dokumentasi ----
    out = OUTPUT_DIR
    out.mkdir(parents=True, exist_ok=True)

    _remove_bak_files(out)
    _ensure_empty_dirs(out)
    _ensure_gitkeep_in_empty(out)
    _copy_env_example(out)
    _copy_character_profiles(out)      # config/character_profiles.json (Jane Doe / Midori)
    _copy_local_piper_models(out)      # models/piper/piper_state.json + local ONNX + Kokoro payloads
    _write_readme_deploy(out)

    # Pastikan aset web ada di SAMPING `.exe` (`<base>/resources/web`), bukan
    # hanya di dalam `_internal/` (PyInstaller --onedir menaruh --add-data di _internal).
    _publish_web_assets(out)

    _ensure_empty_dirs(out)
    _ensure_gitkeep_in_empty(out)
    _remove_bak_files(out)

    exe_path = out / f"{APP_NAME}.exe"
    print("\n" + "=" * 72)
    print("  BUILD SELESAI")
    print(f"  Output : {out}")
    print(f"  Exe    : {exe_path}  ({'ada' if exe_path.exists() else 'TIDAK ditemukan'})")
    print("  Salin .env.example -> .env; letakkan piper.exe, model Piper/RVC, model Live2D.")
    print("  Lihat README_DEPLOY.txt.")
    print("=" * 72)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=f"Build {APP_NAME}.exe dengan PyInstaller --onedir")
    parser.add_argument("--clean", action="store_true", help="Hapus build/ & dist/ sebelum build.")
    parser.add_argument("--no-run", action="store_true", help="Tampilkan argumen PyInstaller tanpa menjalankan.")
    args = parser.parse_args()
    return run_build(clean=args.clean, no_run=args.no_run)


if __name__ == "__main__":
    sys.exit(main())
