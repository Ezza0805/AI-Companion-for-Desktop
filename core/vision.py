"""
core/vision.py — On-Demand Screen Awareness / Vision (Tahap 7)
=============================================================
Kemampuan opsional bagi asisten melihat layar saat diminta pengguna.

`capture_screen_base64(max_width=1024, quality=85)`:
  - Tangkap layar utama via `PIL.ImageGrab.grab()` (atau `mss` bila tersedia).
  - Resize proporsional maks lebar `max_width` px.
  - Konversi ke JPEG *base64* (hemat bandwidth/VRAM) untuk dikirim ke Ollama
    parameter `images`.
`is_vision_request(text)`:
  - True bila transkrip pengguna mengandung frasa pemicu (mis. "lihat layar",
    "di layar", "baca ini", "apa yang sedang aku buka", "screen", "lihat ini").
`screen_capture_available()` / `capture_screen_jpeg(...)`:
  - Varian balikan bytes.

Graceful: bila tangkapan layar gagal, kembalikan None; tidak *crash*.

Aktif hanya bila `ENABLE_VISION=true` di `.env` (diperiksa caller, `main.py`).
Model vision: `OLLAMA_VISION_MODEL` (kosong -> pakai `OLLAMA_MODEL`); bila
model tidak mendukung gambar, `core.llm` menangani *error* anggun.
"""

from __future__ import annotations

import base64
import io
from typing import Optional

from loguru import logger

# ---------------------------------------------------------------------------
# Pemicu intent vision (Bahasa Indonesia + Inggris)
# ---------------------------------------------------------------------------

VISION_TRIGGERS: tuple[str, ...] = (
    "lihat layar",
    "di layar",
    "baca ini",
    "apa yang sedang aku buka",
    "screen",
    "lihat ini",
    # tambahan kompatibel
    "lihat ini",
    "lihat apa ini",
    "lihat halaman",
    "lihat gambar",
    "baca layar",
    "apa ini",
    "what am i looking at",
    "what's on my screen",
    "look at my screen",
    "read this",
    "look at this",
)

# trigger unik (dedupe)
VISION_TRIGGERS = tuple(dict.fromkeys(VISION_TRIGGERS))


def is_vision_request(text: str) -> bool:
    """True bila teks user mengandung frasa pemicu screen-awareness."""
    t = (text or "").strip().lower()
    if not t:
        return False
    return any(trigger in t for trigger in VISION_TRIGGERS)


def screen_capture_available() -> bool:
    """Cek PIL.ImageGrab atau mss tersedia."""
    try:
        from PIL import ImageGrab  # noqa: F401
        return True
    except Exception:
        pass
    try:
        import mss  # noqa: F401
        return True
    except Exception:
        return False


def capture_screen_jpeg(max_width: int = 1024, quality: int = 85) -> Optional[bytes]:
    """Tangkap layar utama -> JPEG bytes; None bila gagal."""
    image = _grab_screen()
    if image is None:
        return None
    try:
        image = image.convert("RGB")
        w, h = image.size
        if w > max_width and w > 0:
            ratio = max_width / float(w)
            image = image.resize((max_width, max(1, int(h * ratio))))
        buf = io.BytesIO()
        image.save(buf, format="JPEG", quality=quality, optimize=True)
        return buf.getvalue()
    except Exception as e:
        logger.warning(f"Konversi screenshot ke JPEG gagal: {e}")
        return None


def capture_screen_base64(max_width: int = 1024, quality: int = 85) -> Optional[str]:
    """
    Tangkap layar utama, resize proporsional maks `max_width`, konversi JPEG
    base64. Kembalikan string base64; None bila gagal.
    """
    jpeg = capture_screen_jpeg(max_width=max_width, quality=quality)
    if jpeg is None:
        return None
    try:
        return base64.b64encode(jpeg).decode("ascii")
    except Exception as e:
        logger.warning(f"Base64 screenshot gagal: {e}")
        return None


def _grab_screen():
    """PIL.ImageGrab.grab() atau mss (jika tersedia)."""
    # 1) mss (lebih cepat) bila tersedia
    try:
        import mss  # type: ignore
        from PIL import Image

        with mss.mss() as sct:
            monitor = sct.monitors[1] if len(sct.monitors) > 1 else sct.monitors[0]
            shot = sct.grab(monitor)
            return Image.frombytes("RGB", shot.size, shot.bgra, "raw", "BGRX")
    except ImportError:
        pass
    except Exception as e:
        logger.debug(f"mss grab gagal, fallback ImageGrab: {e}")

    # 2) PIL.ImageGrab
    try:
        from PIL import ImageGrab

        return ImageGrab.grab()
    except Exception as e:
        logger.warning(f"Screen capture gagal (ImageGrab): {e}")
        return None
