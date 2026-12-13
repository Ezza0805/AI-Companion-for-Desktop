"""
ui/tray.py — System Tray Icon (pystray + Pillow) — Tahap 7
==========================================================
Ikon *system tray* Windows dengan menu klik kanan untuk kontrol cepat Jane Doe:

  - Tampilkan / Sembunyikan Avatar   -> `toggle_visibility()`
  - Mute / Unmute Mikrofon           -> `toggle_mute()`
  - Hentikan Suara                   -> `stop_speaking()`
  - Reset Posisi & Skala Jendela     -> `reset_window_bounds()`
  - Keluar Aplikasi                  -> `close_app()` (bersihkan thread, tray, audio)

Ikon lingkaran gradien dibuat secara programatik (tanpa file `.ico`/`.png`)
bila tidak ada ikon di `resources/web/`. Graceful bila `pystray` tidak ada.

Gunakan:
    tray = SystemTray(app)          # app: VTuberAssistant-like
    tray.start()                    # jalankan di thread terpisah (daemon)
    ...
    tray.stop()
"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any, Callable, Optional

from loguru import logger

try:
    import pystray  # type: ignore
    from PIL import Image, ImageDraw  # type: ignore
    _PYSTRAY_AVAILABLE = True
except Exception as _e:  # pragma: no cover
    pystray = None  # type: ignore
    Image = None  # type: ignore
    ImageDraw = None  # type: ignore
    _PYSTRAY_AVAILABLE = False
    logger.warning(f"pystray/Pillow tidak tersedia; system tray dinonaktifkan. ({_e})")


# Warna gradien ikon (ungu -> teal)
_GRAD_START = (0x6C, 0x5C, 0xE7)
_GRAD_END = (0x00, 0xB8, 0x94)


def _lerp(a: int, b: int, t: float) -> int:
    return int(round(a + (b - a) * t))


def create_gradient_circle_icon(size: int = 64) -> "Image.Image":
    """
    Buat ikon lingkaran gradien RGBA secara programatik (tanpa file .ico/.png).
    """
    if Image is None or ImageDraw is None:  # pragma: no cover
        raise RuntimeError("Pillow tidak tersedia.")
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    cx = cy = size / 2.0
    radius = size / 2.0 - 1.0
    # Lingkaran gradien radial: ring konsentris dari tepi -> tengah
    steps = max(8, size // 2)
    for i in range(steps, 0, -1):
        t = i / steps  # 1 (tepi) .. ~0 (tengah)
        r = radius * (i / steps)
        # gradien dari _GRAD_START (tengah) ke _GRAD_END (tepi)
        mix = 1.0 - t
        color = (
            _lerp(_GRAD_START[0], _GRAD_END[0], mix),
            _lerp(_GRAD_START[1], _GRAD_END[1], mix),
            _lerp(_GRAD_START[2], _GRAD_END[2], mix),
            255,
        )
        draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=color)
    # titik highlight tipis
    draw.ellipse(
        [cx - radius * 0.45, cy - radius * 0.45, cx - radius * 0.05, cy - radius * 0.05],
        fill=(255, 255, 255, 60),
    )
    return img


def _find_icon_file() -> Optional[Path]:
    """Cari ikon .ico/.png di resources/web/ (opsional)."""
    try:
        from core.paths import get_web_dir

        web = get_web_dir()
        for name in ("jian.ico", "app.ico", "tray.ico", "jian.png", "app.png", "tray.png", "icon.png"):
            p = web / name
            if p.is_file():
                return p
    except Exception:
        pass
    return None


def _load_icon_image(size: int = 64) -> "Image.Image":
    icon_file = _find_icon_file()
    if icon_file is not None and Image is not None:
        try:
            img = Image.open(str(icon_file)).convert("RGBA")
            img = img.resize((size, size))
            return img
        except Exception as e:
            logger.debug(f"Gagal memuat ikon {icon_file}: {e}; pakai ikon gradien.")
    return create_gradient_circle_icon(size)


class SystemTray:
    """System tray icon + menu (pystray) di thread daemon terpisah."""

    def __init__(self, app: Any, title: str = "Jane Doe", icon_size: int = 64) -> None:
        self.app = app
        self.title = title
        self.icon_size = icon_size
        self.icon: Any = None
        self._thread: Optional[threading.Thread] = None
        self._started = threading.Event()

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def start(self) -> None:
        """Jalankan tray icon di thread daemon. No-op bila pystray tak ada."""
        if not _PYSTRAY_AVAILABLE:
            logger.warning("System tray dilewati (pystray tidak tersedia).")
            return
        if self._thread is not None and self._thread.is_alive():
            return

        image = _load_icon_image(self.icon_size)
        self.icon = pystray.Icon(
            name="jane-doe-vtuber",
            icon=image,
            title=self.title,
            menu=self._build_menu(),
        )

        def _run() -> None:
            try:
                self._started.set()
                # `run_detached` bila ada; selain itu blocking `run` di thread ini
                if hasattr(self.icon, "run_detached"):
                    self.icon.run_detached()
                else:
                    self.icon.run()
            except Exception as e:  # pragma: no cover
                logger.warning(f"System tray run error: {e}")

        self._thread = threading.Thread(target=_run, name="vtuber-tray", daemon=True)
        self._thread.start()
        logger.info("System tray icon aktif.")

    def stop(self) -> None:
        """Hentikan tray icon secara bersih."""
        icon = self.icon
        if icon is not None:
            try:
                icon.visible = False
            except Exception:
                pass
            try:
                icon.stop()
            except Exception:
                pass
        self.icon = None

    # ------------------------------------------------------------------
    # Menu
    # ------------------------------------------------------------------

    def _build_menu(self) -> Any:
        assert pystray is not None
        return pystray.Menu(
            pystray.MenuItem(
                "Tampilkan / Sembunyikan Avatar",
                self._on_toggle_visibility,
                default=True,
            ),
            pystray.MenuItem(
                "Switch to Overlay / Windowed Mode",
                self._on_toggle_ui_mode,
                checked=lambda _item: self._is_overlay_mode(),
            ),
            pystray.MenuItem(
                "Mute / Unmute Mikrofon",
                self._on_toggle_mute,
                checked=lambda _item: self._is_muted(),
            ),
            pystray.MenuItem("Hentikan Suara", self._on_stop_speaking),
            pystray.MenuItem("Reset Posisi & Skala Jendela", self._on_reset_bounds),
            pystray.Menu.SEPARATOR,
            pystray.MenuItem("Keluar Aplikasi", self._on_close_app),
        )

    def refresh_menu(self) -> None:
        """Refresh tray menu checkmarks after state changes."""
        icon = self.icon
        if icon is not None and hasattr(icon, "update_menu"):
            try:
                icon.update_menu()
            except Exception as exc:
                logger.debug(f"Tray update_menu warning: {exc}")

    # ------------------------------------------------------------------
    # Callbacks
    # ------------------------------------------------------------------

    def _call(self, name: str, *args: Any) -> None:
        fn = getattr(self.app, name, None)
        if fn is None:
            logger.debug(f"app tidak punya {name}; tray callback dilewati.")
            return
        try:
            fn(*args)
        except Exception as e:
            logger.warning(f"tray callback {name} error: {e}")

    def _on_toggle_visibility(self, _icon: Any = None, _item: Any = None) -> None:
        self._call("toggle_visibility")

    def _on_toggle_ui_mode(self, _icon: Any = None, _item: Any = None) -> None:
        self._call("toggle_ui_mode")

    def _on_toggle_mute(self, _icon: Any = None, _item: Any = None) -> None:
        self._call("toggle_mute")

    def _on_stop_speaking(self, _icon: Any = None, _item: Any = None) -> None:
        self._call("stop_speaking")

    def _on_reset_bounds(self, _icon: Any = None, _item: Any = None) -> None:
        self._call("reset_window_bounds")

    def _on_close_app(self, _icon: Any = None, _item: Any = None) -> None:
        self._call("close_app")

    def _is_muted(self) -> bool:
        try:
            val = getattr(self.app, "is_muted", False)
            if callable(val):
                val = val()
            return bool(val)
        except Exception:
            return False

    def _is_overlay_mode(self) -> bool:
        """Return True when the active UI mode is 'overlay'."""
        try:
            mode = getattr(self.app, "ui_mode", "window")
            if callable(mode):
                mode = mode()
            return str(mode).strip().lower() == "overlay"
        except Exception:
            return False
