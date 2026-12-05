"""
ui/app_window.py — DesktopAppWindow & JsApi (PyWebView Desktop Pet)
====================================================================
Mengelola jendela desktop transparan tanpa bingkai (frameless) menggunakan
Edge WebView2 bawaan Windows via pywebview.

Fitur utama:
  - Jendela frameless, transparan, always-on-top, di pojok kanan bawah layar.
  - Mini HTTP server lokal ringan untuk menyajikan resources/web & resources/avatar
    tanpa kendala CORS pada file:// URI.
  - JsApi untuk komunikasi tombol HUD JS -> Python (toggle_mute, stop_speaking, close_app).

Gunakan:
    from core.avatar import AvatarController
    from ui.app_window import DesktopAppWindow

    avatar = AvatarController()
    app = DesktopAppWindow(avatar=avatar)
    app.run(on_ready=my_background_func)
"""

from __future__ import annotations

import functools
import http.server
import os
import socketserver
import threading
from pathlib import Path
from typing import Any, Callable, Optional

import webview
from dotenv import load_dotenv
from loguru import logger

from core.avatar import AvatarController
from core.paths import get_base_dir, get_resource_dir

# ---------------------------------------------------------------------------
# Load .env  (path dinamis: script & `.exe` frozen — core/paths.py)
# ---------------------------------------------------------------------------
_PROJECT_ROOT = get_base_dir()
_RESOURCES_DIR = get_resource_dir()
_ENV_PATH = _PROJECT_ROOT / ".env"
load_dotenv(dotenv_path=_ENV_PATH, override=False)


# ---------------------------------------------------------------------------
# Helpers konfigurasi .env
# ---------------------------------------------------------------------------

def _env_int(key: str, default: int) -> int:
    try:
        return int(os.environ.get(key, default))
    except (ValueError, TypeError):
        return default


def _env_bool(key: str, default: bool) -> bool:
    raw = os.environ.get(key)
    if raw is None:
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def _env_str(key: str, default: str) -> str:
    return os.environ.get(key, default).strip()


# ---------------------------------------------------------------------------
# Cursor Tracking helpers (Windows, tanpa dependensi eksternal berat)
# ---------------------------------------------------------------------------

def _get_cursor_pos() -> Optional[tuple[int, int]]:
    """Posisi kursor layar Windows `(x, y)` pixel via `ctypes.windll.user32.GetCursorPos`."""
    if os.name != "nt":
        return None
    try:
        import ctypes
        from ctypes import wintypes

        pt = wintypes.POINT()
        if not ctypes.windll.user32.GetCursorPos(ctypes.byref(pt)):
            return None
        return int(pt.x), int(pt.y)
    except Exception:
        return None


def _clamp_signed(v: float) -> float:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return 0.0
    return max(-1.0, min(1.0, f))


def _window_geometry(window: Any) -> Optional[tuple[float, float, float, float]]:
    """Ambil `(x, y, width, height)` jendela; None bila tidak bisa dibaca."""
    try:
        x = float(window.x)
        y = float(window.y)
        w = float(window.width)
        h = float(window.height)
        if w <= 0 or h <= 0:
            return None
        return x, y, w, h
    except (TypeError, ValueError, AttributeError):
        return None


# ---------------------------------------------------------------------------
# Lightweight Local Static Server untuk folder resources/
# ---------------------------------------------------------------------------

class _QuietResourceHandler(http.server.SimpleHTTPRequestHandler):
    """HTTP handler sunyi untuk menyajikan folder resources/ lokal."""

    extensions_map = {
        **http.server.SimpleHTTPRequestHandler.extensions_map,
        ".js": "application/javascript; charset=utf-8",
        ".json": "application/json; charset=utf-8",
        ".html": "text/html; charset=utf-8",
        ".moc3": "application/octet-stream",
        ".png": "image/png",
    }

    def log_message(self, format: str, *args: Any) -> None:
        # Hindari spam log terminal setiap request file statis
        return


class _ThreadingStaticServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


class _CursorTracker(threading.Thread):
    """
    Thread latar belakang ~25 FPS: baca posisi kursor (`GetCursorPos`),
    hitung posisi relatif terhadap titik tengah jendela avatar, normalisasi +
    clamp `[-1,1]`, kirim `AvatarController.set_cursor_target(x, y)`.

    Hanya aktif bila jendela terlihat. `+Y` Live2D mengarah ke atas (kebalikan
    koordinat layar Windows). Semua error diam-diam diabaikan.
    """

    def __init__(self, window_getter, visible_getter, avatar: AvatarController, fps: float = 25.0) -> None:
        super().__init__(name="vtuber-cursor-tracker", daemon=True)
        self._window_getter = window_getter
        self._visible_getter = visible_getter
        self._avatar = avatar
        self._interval = max(0.008, 1.0 / max(1.0, fps))
        self._stop_event = threading.Event()

    def stop(self) -> None:
        self._stop_event.set()

    def run(self) -> None:
        while not self._stop_event.is_set():
            try:
                self._tick()
            except Exception:
                pass
            self._stop_event.wait(self._interval)

    def _tick(self) -> None:
        try:
            if not self._visible_getter():
                return
        except Exception:
            return
        win = None
        try:
            win = self._window_getter()
        except Exception:
            win = None
        if win is None:
            return

        pos = _get_cursor_pos()
        if pos is None:
            return
        geo = _window_geometry(win)
        if geo is None:
            return

        x, y, w, h = geo
        center_x = x + w / 2.0
        center_y = y + h / 2.0
        cx, cy = pos

        # Normalisasi terhadap setengah lebar/tinggi jendela; clamp [-1,1]
        norm_x = _clamp_signed((cx - center_x) / (w / 2.0))
        # Kebalikan koordinat: sumbu Y Live2D positif ke atas; layar Windows ke bawah
        norm_y = _clamp_signed((center_y - cy) / (h / 2.0))

        self._avatar.set_cursor_target(norm_x, norm_y)


# ---------------------------------------------------------------------------
# JsApi — Bridge JS -> Python untuk tombol Mini-HUD
# ---------------------------------------------------------------------------

class JsApi:
    """Objek yang diekspos ke window.pywebview.api di JavaScript."""

    def __init__(
        self,
        avatar: AvatarController,
        model_url: str = "",
        on_toggle_mute: Optional[Callable[[bool], None]] = None,
        on_stop_speaking: Optional[Callable[[], None]] = None,
        on_close: Optional[Callable[[], None]] = None,
    ) -> None:
        self._avatar = avatar
        self._model_url = model_url
        self._on_toggle_mute = on_toggle_mute
        self._on_stop_speaking = on_stop_speaking
        self._on_close = on_close
        self._window: Any = None
        self.is_muted: bool = False

    def set_window(self, window: Any) -> None:
        self._window = window

    def get_initial_config(self) -> dict[str, Any]:
        """Dipanggil oleh avatar.js saat pywebviewready untuk memuat konfigurasi awal."""
        return {
            "model_url": self._model_url,
            "muted": self.is_muted,
        }

    def on_avatar_ready(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        """
        Dipanggil dari jembatan JavaScript (avatar.js) saat renderer avatar
        selesai dimuat (DOM + model `.model3.json` / fallback + `.exp3.json`)
        dan siap menerima perintah dari Python.

        Menandai `AvatarController.mark_ready()`, sehingga
        `controller.wait_until_ready(timeout=...)` dari worker thread terpenuhi.
        """
        self._avatar.mark_ready()
        return {"ready": True}

    def toggle_mute(self) -> dict[str, Any]:
        """Toggle status mute mikrofon dan teruskan ke callback Python."""
        self.is_muted = not self.is_muted
        logger.info(f"HUD tombol Mute diklik -> muted={self.is_muted}")

        if self._on_toggle_mute is not None:
            try:
                self._on_toggle_mute(self.is_muted)
            except Exception as e:
                logger.warning(f"on_toggle_mute callback error: {e}")

        # Sinkronkan tampilan + status di AvatarController; pembacaan mic
        # dihentikan oleh callback `toggle_mute` di layer orkestrator.
        try:
            self._avatar.set_muted_ui(self.is_muted)
        except Exception as e:
            logger.debug(f"set_muted_ui warning: {e}")
        self._avatar.set_status("Mic Muted" if self.is_muted else "Siap")
        return {"muted": self.is_muted}

    def stop_speaking(self) -> dict[str, Any]:
        """
        Hentikan suara TTS yang sedang diputar (interupsi seketika).

        Trigger `interrupt_event` di layer orkestrator (callback `on_stop_speaking`),
        tutup mulut `setMouthOpen(0.0)`, kembalikan ekspresi `netral`, HUD `Siap`.
        """
        logger.info("HUD tombol Stop Suara diklik.")
        self._avatar.set_mouth_open(0.0)

        if self._on_stop_speaking is not None:
            try:
                self._on_stop_speaking()
            except Exception as e:
                logger.warning(f"on_stop_speaking callback error: {e}")

        self._avatar.set_mouth_open(0.0)
        self._avatar.set_emotion("netral")
        self._avatar.set_status("Siap")
        return {"stopped": True}

    def close_app(self) -> dict[str, Any]:
        """Tutup jendela aplikasi dengan bersih."""
        logger.info("HUD tombol Tutup diklik.")
        if self._on_close is not None:
            try:
                self._on_close()
            except Exception as e:
                logger.warning(f"on_close callback error: {e}")

        self._avatar.mark_closed()
        if self._window is not None:
            try:
                self._window.destroy()
            except Exception as e:
                logger.debug(f"window.destroy() warning: {e}")
        return {"closed": True}


# ---------------------------------------------------------------------------
# DesktopAppWindow — Pengelola Jendela PyWebView
# ---------------------------------------------------------------------------

class DesktopAppWindow:
    """
    Membuat dan menjalankan jendela PyWebView transparan tanpa bingkai
    di pojok kanan bawah layar.
    """

    def __init__(
        self,
        avatar: Optional[AvatarController] = None,
        on_toggle_mute: Optional[Callable[[bool], None]] = None,
        on_stop_speaking: Optional[Callable[[], None]] = None,
        on_close: Optional[Callable[[], None]] = None,
        title: str = "Jian — 2D VTuber AI Assistant",
    ) -> None:
        self.avatar: AvatarController = avatar or AvatarController()
        self.title: str = title

        # Baca konfigurasi jendela dari .env
        self.width: int = max(240, _env_int("WINDOW_WIDTH", 380))
        self.height: int = max(280, _env_int("WINDOW_HEIGHT", 520))
        self.always_on_top: bool = _env_bool("WINDOW_ALWAYS_ON_TOP", True)
        self.avatar_model_raw: str = _env_str("AVATAR_MODEL_PATH", "")

        # Tahap 7: Cursor tracking
        self.cursor_tracking_enabled: bool = _env_bool("ENABLE_CURSOR_TRACKING", True)
        self._visible_event = threading.Event()
        self._visible_event.set()
        self._cursor_tracker: Optional[_CursorTracker] = None

        self._server: Optional[_ThreadingStaticServer] = None
        self._server_thread: Optional[threading.Thread] = None
        self._port: int = 0

        model_url = self._resolve_model_url(self.avatar_model_raw)
        self.api = JsApi(
            avatar=self.avatar,
            model_url=model_url,
            on_toggle_mute=on_toggle_mute,
            on_stop_speaking=on_stop_speaking,
            on_close=on_close,
        )
        self.window: Any = None

    def _resolve_model_url(self, raw_path: str) -> str:
        """
        Ubah AVATAR_MODEL_PATH menjadi URL relatif di static server jika file
        .model3.json benar-benar ada di dalam folder resources/.
        """
        if not raw_path:
            return ""

        candidate = Path(raw_path)
        if not candidate.is_absolute():
            candidate = (_PROJECT_ROOT / candidate).resolve()

        if not candidate.is_file():
            logger.info(
                f"AVATAR_MODEL_PATH '{raw_path}' belum tersedia — "
                "menggunakan avatar 2D animasi Canvas bawaan."
            )
            return ""

        try:
            rel = candidate.relative_to(_RESOURCES_DIR.resolve())
            url = "/" + rel.as_posix()
            logger.info(f"Model Live2D terdeteksi: {url}")
            return url
        except ValueError:
            logger.warning(
                f"AVATAR_MODEL_PATH harus berada di dalam folder resources/: {candidate}"
            )
            return ""

    def _start_static_server(self) -> int:
        """Jalankan static HTTP server lokal untuk folder resources/."""
        if not _RESOURCES_DIR.is_dir():
            raise FileNotFoundError(f"Folder resources tidak ditemukan: {_RESOURCES_DIR}")

        handler_cls = functools.partial(
            _QuietResourceHandler,
            directory=str(_RESOURCES_DIR),
        )
        self._server = _ThreadingStaticServer(("127.0.0.1", 0), handler_cls)
        self._port = int(self._server.server_address[1])

        self._server_thread = threading.Thread(
            target=self._server.serve_forever,
            name="vtuber-static-server",
            daemon=True,
        )
        self._server_thread.start()
        logger.debug(f"Static resource server berjalan di http://127.0.0.1:{self._port}/")
        return self._port

    def _stop_static_server(self) -> None:
        if self._server is not None:
            try:
                self._server.shutdown()
                self._server.server_close()
            except Exception as e:
                logger.debug(f"Error saat menutup static server: {e}")
            finally:
                self._server = None
                logger.debug("Static resource server dihentikan.")

    def _compute_bottom_right_position(
        self, margin_x: int = 20, margin_y: int = 52
    ) -> tuple[int, int]:
        """Hitung posisi awal jendela di pojok kanan bawah layar utama."""
        try:
            screens = webview.screens
            if screens:
                primary = screens[0]
                pos_x = max(0, int(primary.width) - self.width - margin_x)
                pos_y = max(0, int(primary.height) - self.height - margin_y)
                return pos_x, pos_y
        except Exception as e:
            logger.debug(f"Gagal membaca resolusi layar: {e}")
        return 100, 100

    def create(self, on_ready: Optional[Callable[[], None]] = None) -> Any:
        """Buat instance pywebview Window dan pasang lifecycle event handlers."""
        port = self._start_static_server()
        url = f"http://127.0.0.1:{port}/web/index.html"
        pos_x, pos_y = self._compute_bottom_right_position()

        logger.info(
            f"Membuat jendela desktop pet: {self.width}x{self.height} "
            f"di ({pos_x}, {pos_y}) | on_top={self.always_on_top}"
        )

        self.window = webview.create_window(
            title=self.title,
            url=url,
            js_api=self.api,
            width=self.width,
            height=self.height,
            x=pos_x,
            y=pos_y,
            resizable=False,
            frameless=True,
            easy_drag=False,
            shadow=False,
            transparent=True,
            on_top=self.always_on_top,
        )

        self.api.set_window(self.window)
        self.avatar.attach_window(self.window)

        def _on_loaded() -> None:
            # Catatan: `mark_ready()` TIDAK dipanggil di sini.
            # Sinyal readiness avatar berasal dari jembatan JavaScript
            # (`JsApi.on_avatar_ready` dipanggil avatar.js saat renderer siap),
            # sehingga `wait_until_ready()` menunggu model `.model3.json` +
            # `.exp3.json` benar-benar selesai dimuat.
            if on_ready is not None:
                threading.Thread(
                    target=on_ready,
                    name="vtuber-app-ready",
                    daemon=True,
                ).start()

        def _on_closed() -> None:
            self.avatar.mark_closed()
            self._visible_event.clear()
            self._stop_cursor_tracking()
            self._stop_static_server()

        self.window.events.loaded += _on_loaded
        self.window.events.closed += _on_closed

        # Tahap 7: cursor eye & head tracking
        self._start_cursor_tracking()
        return self.window

    def run(
        self,
        on_ready: Optional[Callable[[], None]] = None,
        debug: bool = False,
    ) -> None:
        """
        Buat jendela dan jalankan GUI event loop di main thread.
        Wajib dipanggil dari main thread.
        """
        if self.window is None:
            self.create(on_ready=on_ready)

        try:
            webview.start(debug=debug)
        finally:
            self.avatar.mark_closed()
            self._stop_static_server()

    # ------------------------------------------------------------------
    # Tahap 7: visibility, reset bounds, cursor tracking
    # ------------------------------------------------------------------

    @property
    def is_visible(self) -> bool:
        return self._visible_event.is_set() and self.window is not None

    def show(self) -> None:
        """Tampilkan jendela."""
        if self.window is not None:
            try:
                self.window.show()
            except Exception as e:
                logger.debug(f"window.show() warning: {e}")
        self._visible_event.set()

    def hide(self) -> None:
        """Sembunyikan jendela."""
        self._visible_event.clear()
        if self.window is not None:
            try:
                self.window.hide()
            except Exception as e:
                logger.debug(f"window.hide() warning: {e}")

    def toggle_visibility(self) -> bool:
        """Toggle tampil/sembunyi jendela; kembalikan status visible."""
        if self.is_visible:
            self.hide()
            return False
        self.show()
        return True

    def reset_window_bounds(self, margin_x: int = 20, margin_y: int = 52) -> None:
        """Reset posisi (kanan bawah) & skala jendela ke default; tampilkan jendela."""
        if self.window is None:
            return
        pos_x, pos_y = self._compute_bottom_right_position(margin_x=margin_x, margin_y=margin_y)
        try:
            self.window.resize(self.width, self.height)
        except Exception as e:
            logger.debug(f"window.resize() warning: {e}")
        try:
            self.window.move(pos_x, pos_y)
        except Exception as e:
            logger.debug(f"window.move() warning: {e}")
        self.show()

    def _start_cursor_tracking(self) -> None:
        if not self.cursor_tracking_enabled:
            return
        if self._cursor_tracker is not None and self._cursor_tracker.is_alive():
            return
        self._cursor_tracker = _CursorTracker(
            window_getter=lambda: self.window,
            visible_getter=self._visible_event.is_set,
            avatar=self.avatar,
            fps=25.0,
        )
        self._cursor_tracker.start()

    def _stop_cursor_tracking(self) -> None:
        if self._cursor_tracker is not None:
            self._cursor_tracker.stop()
            self._cursor_tracker = None

    def close(self) -> None:
        """Tutup jendela dari kode Python."""
        self.api.close_app()


# ---------------------------------------------------------------------------
# Helper: buat jendela avatar transparan
# ---------------------------------------------------------------------------

def create_avatar_window(
    avatar: Optional[AvatarController] = None,
    *,
    on_ready: Optional[Callable[[], None]] = None,
    title: str = "Jian — 2D VTuber AI Assistant",
    on_toggle_mute: Optional[Callable[[bool], None]] = None,
    on_stop_speaking: Optional[Callable[[], None]] = None,
    on_close: Optional[Callable[[], None]] = None,
) -> DesktopAppWindow:
    """
    Buat jendela desktop transparan (frameless, shadow=False, easy_drag=False,
    always-on-top) untuk avatar Live2D model `简`, lalu kembalikan
    `DesktopAppWindow`.

    Jendela transparan dibuat dengan `webview.create_window(transparent=True,
    frameless=True, shadow=False, easy_drag=False, ...)`. Static HTTP server
    lokal untuk `resources/` dijalankan otomatis agar pemuatan `简.model3.json`
    dan file `.exp3.json` bebas dari pemblokiran CORS file lokal.

    WAJIB dipanggil sebelum `webview.start(...)`. Event loop dijalankan
    terpisah, mis. `webview.start(http_server=True, debug=False)`.

    Readiness tidak dipastikan di sini; tunggu sinyal dari jembatan JavaScript
    `on_avatar_ready` lewat `avatar.wait_until_ready(timeout=...)`.
    """
    controller = avatar if avatar is not None else AvatarController(backend="pywebview")

    app = DesktopAppWindow(
        avatar=controller,
        on_toggle_mute=on_toggle_mute,
        on_stop_speaking=on_stop_speaking,
        on_close=on_close,
        title=title,
    )
    app.create(on_ready=on_ready)
    return app


# ---------------------------------------------------------------------------
# Alias kompatibel: nama `JsApiBridge` (jembatan API JS <-> Python)
# ---------------------------------------------------------------------------

# Requirement Tahap 6 menyebut "jembatan API (JsApiBridge)"; implementasi
# konkretnya adalah `JsApi`. Alias ini menjaga kedua nama tetap bisa dipakai.
JsApiBridge = JsApi
