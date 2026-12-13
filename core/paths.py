"""
core/paths.py — Resolusi Path Dinamis (Script & Frozen `.exe` / PyInstaller)
============================================================================
Satu sumber kebenaran untuk lokasi dasar aplikasi agar kode bekerja baik saat
berjalan sebagai skrip Python biasa maupun sebagai aplikasi `.exe` mandiri
hasil PyInstaller mode `--onedir`.

Fungsi utama:
    get_base_dir() -> Path
        - Bila `sys.frozen` benar (PyInstaller/Nuitka `.exe`):
              Path(sys.executable).parent
          (folder tempat `Jian-VTuber-Assistant.exe` berada; folder `resources/`,
           `models/`, `bin/`, `.env` ditaruh di samping `.exe`, bukan di dalam
           folder sementara `_internal/`).
        - Bila skrip Python biasa:
              Path(__file__).resolve().parent.parent
          (root proyek; `core/paths.py` berada satu level di bawah root).

Pencarian folder yang sudah disambungkan ke `get_base_dir()`:
    resources/   -> get_resource_dir() / resources_web_dir() / web_dir()
    models/      -> get_models_dir()   (piper/, rvc/, whisper/)
    bin/         -> get_bin_dir()      (piper/ binary)
    .env         -> get_env_path()

Gunakan:
    from core.paths import get_base_dir, resolve_path, get_resource_dir
    models_dir = get_base_dir() / "models"
    piper_exe  = resolve_path("bin/piper/piper.exe")
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

# Nama modul ini berada di `core/`, jadi root proyek = parent.parent
_SOURCE_ROOT = Path(__file__).resolve().parent.parent

APP_NAME = "Jian-VTuber-Assistant"


def get_base_dir() -> Path:
    """
    Kembalikan direktori dasar aplikasi secara dinamis.

    - `getattr(sys, "frozen", False)` True  -> `Path(sys.executable).parent`
      (folder instalasi `.exe`, tempat `resources/`, `models/`, `bin/`, `.env`
       berada, di samping `Jian-VTuber-Assistant.exe`).
    - Sebaliknya                            -> `Path(__file__).resolve().parent.parent`
      (root proyek saat berjalan sebagai skrip Python biasa).
    """
    if getattr(sys, "frozen", False):
        # PyInstaller `--onedir`: sys.executable = .../dist/<app>/<app>.exe
        exe_parent = Path(sys.executable).parent
        if exe_parent.is_dir():
            return exe_parent
        # Fallback sangat defensif (seharusnya tidak pernah tercapai)
        return _SOURCE_ROOT
    return _SOURCE_ROOT


def resolve_path(raw_path: str | os.PathLike[str]) -> Path:
    """
    Ubah `raw_path` menjadi `Path` absolut.
    Path relatif di-resolve terhadap `get_base_dir()`.
    """
    p = Path(raw_path)
    if p.is_absolute():
        return p.resolve()
    return (get_base_dir() / p).resolve()


def get_resource_dir() -> Path:
    """
    Folder `resources/` (aset Live2D + web).

    Cari berurutan (kompatibel skrip & `.exe` PyInstaller `--onedir`):
      1. `<base>/resources`                 (root proyek / samping `.exe`)
      2. `sys._MEIPASS/resources`           (bundle PyInstaller sementara)
      3. `<base>/_internal/resources`       (`--onedir` PyInstaller 6+)
    Kembalikan kandidat pertama yang ada; default `<base>/resources`.
    """
    base = get_base_dir()
    candidates: list[Path] = [base / "resources"]
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        candidates.append(Path(meipass) / "resources")
    candidates.append(base / "_internal" / "resources")
    for cand in candidates:
        try:
            if cand.is_dir():
                return cand
        except OSError:
            continue
    return base / "resources"


def get_web_dir() -> Path:
    """Folder `resources/web/` (halaman avatar pywebview)."""
    return get_resource_dir() / "web"


def get_resources_web_dir() -> Path:
    """Alias `get_web_dir()`."""
    return get_web_dir()


def get_models_dir() -> Path:
    """Folder `models/` (model Piper, RVC, cache Whisper)."""
    return resolve_path("models")


def get_bin_dir() -> Path:
    """Folder `bin/` (binary eksternal, mis. `bin/piper/piper.exe`)."""
    return resolve_path("bin")


def get_config_dir() -> Path:
    """Folder `config/` (profil karakter, konfigurasi non-rahasia)."""
    return get_base_dir() / "config"


def get_config_path(name: str) -> Path:
    """Path file konfigurasi di `config/` (relatif terhadap base dir)."""
    return get_config_dir() / name


def get_env_path() -> Path:
    """Path file `.env` di samping root proyek / `.exe`."""
    return get_base_dir() / ".env"


def get_env_example_path() -> Path:
    """Path file `.env.example` (template publik)."""
    return get_base_dir() / ".env.example"


def __repr__() -> str:  # pragma: no cover - kosmetik
    return f"core.paths(base={get_base_dir()!s}, frozen={getattr(sys, 'frozen', False)})"
