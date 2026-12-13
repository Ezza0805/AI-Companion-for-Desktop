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
from core.character_profiles import get_profile, list_public_profiles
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
# UI Mode constants & Win32 / DWM helpers
# ---------------------------------------------------------------------------

MODE_WINDOW = "window"
MODE_OVERLAY = "overlay"
STUDIO_BG_HEX = "#12151c"


def normalize_ui_mode(mode: Any) -> str:
    """Normalize a UI mode string to 'window' or 'overlay'."""
    raw = str(mode or MODE_WINDOW).strip().lower()
    if raw in ("overlay", "pet", "mini", "character", "character-only"):
        return MODE_OVERLAY
    return MODE_WINDOW


def _dwm_set_window_attr(hwnd: int, attr: int, value: int) -> None:
    """Safely invoke DwmSetWindowAttribute on Windows 10/11."""
    if os.name != "nt" or not hwnd:
        return
    try:
        import ctypes

        ctypes.windll.dwmapi.DwmSetWindowAttribute(
            int(hwnd),
            int(attr),
            ctypes.byref(ctypes.c_int(int(value))),
            4,
        )
    except Exception:
        pass


def _win32_set_window_pos(
    hwnd: int,
    *,
    topmost: bool,
    x: int,
    y: int,
    width: int,
    height: int,
    activate: bool = True,
) -> None:
    """Atomically apply position, size, frame update, and Z-order via SetWindowPos."""
    if os.name != "nt" or not hwnd:
        return
    try:
        import ctypes
        from ctypes import wintypes

        SWP_NOACTIVATE = 0x0010
        SWP_FRAMECHANGED = 0x0020
        SWP_SHOWWINDOW = 0x0040
        HWND_TOPMOST = ctypes.c_void_p(-1)
        HWND_NOTOPMOST = ctypes.c_void_p(-2)

        user32 = ctypes.WinDLL("user32")
        user32.SetWindowPos.argtypes = [
            wintypes.HWND,
            wintypes.HWND,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_uint,
        ]
        user32.SetWindowPos.restype = wintypes.BOOL

        flags = SWP_FRAMECHANGED | SWP_SHOWWINDOW
        if not activate:
            flags |= SWP_NOACTIVATE

        insert_after = HWND_TOPMOST if topmost else HWND_NOTOPMOST
        user32.SetWindowPos(
            wintypes.HWND(hwnd),
            insert_after,
            int(x),
            int(y),
            max(1, int(width)),
            max(1, int(height)),
            flags,
        )
    except Exception as exc:
        logger.debug(f"SetWindowPos warning: {exc}")


# ---------------------------------------------------------------------------
# JsApi — Bridge JS -> Python untuk tombol HUD, Settings, Chat & Mode Switch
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
        ui_mode: str = MODE_WINDOW,
        on_set_ui_mode: Optional[Callable[[str], str]] = None,
        on_toggle_ui_mode: Optional[Callable[[], str]] = None,
        on_get_settings: Optional[Callable[[], dict[str, Any]]] = None,
        on_set_llm_provider: Optional[Callable[[str], dict[str, Any]]] = None,
        on_set_tts_mode: Optional[Callable[[Any], dict[str, Any]]] = None,
        on_set_vision: Optional[Callable[[bool], dict[str, Any]]] = None,
        on_set_speech_speed: Optional[Callable[[float], dict[str, Any]]] = None,
        on_send_message: Optional[Callable[[str], bool]] = None,
        active_character: str = "",
        on_set_character: Optional[Callable[[str], dict[str, Any]]] = None,
    ) -> None:
        self._avatar = avatar
        self._model_url = model_url
        self._on_toggle_mute = on_toggle_mute
        self._on_stop_speaking = on_stop_speaking
        self._on_close = on_close
        self._on_set_ui_mode = on_set_ui_mode
        self._on_toggle_ui_mode = on_toggle_ui_mode
        self._on_get_settings = on_get_settings
        self._on_set_llm_provider = on_set_llm_provider
        self._on_set_tts_mode = on_set_tts_mode
        self._on_set_vision = on_set_vision
        self._on_set_speech_speed = on_set_speech_speed
        self._on_send_message = on_send_message
        self._on_set_character = on_set_character
        self.active_character: str = str(active_character or "").strip().lower()
        self._window: Any = None
        self.is_muted: bool = False
        self.ui_mode: str = normalize_ui_mode(ui_mode)

    def set_window(self, window: Any) -> None:
        self._window = window

    def _active_profile_payload(self) -> dict[str, Any]:
        try:
            return get_profile(self.active_character or None).public_dict()
        except Exception as exc:  # pragma: no cover - defensive
            logger.warning(f"Gagal memuat profil karakter aktif: {exc}")
            return {}

    def get_initial_config(self) -> dict[str, Any]:
        """Return initial UI configuration, active mode, and backend settings on pywebviewready."""
        return {
            "model_url": self._model_url,
            "character": self._active_profile_payload(),
            "characters": list_public_profiles(),
            "muted": self.is_muted,
            "ui_mode": self.ui_mode,
            "settings": self.get_settings(),
        }

    def get_settings(self) -> dict[str, Any]:
        """Return current backend configuration snapshot for the Settings sidebar."""
        if self._on_get_settings is not None:
            try:
                settings = dict(self._on_get_settings() or {})
                settings.setdefault("muted", self.is_muted)
                settings.setdefault("mic_listening", not self.is_muted)
                settings.setdefault("ui_mode", self.ui_mode)
                return settings
            except Exception as exc:
                logger.warning(f"on_get_settings callback error: {exc}")
        return {
            "muted": self.is_muted,
            "mic_listening": not self.is_muted,
            "ui_mode": self.ui_mode,
        }

    def set_ui_mode(self, mode: str) -> dict[str, Any]:
        """Switch UI layout and native window state between 'window' and 'overlay'."""
        target = normalize_ui_mode(mode)
        if self._on_set_ui_mode is not None:
            try:
                target = self._on_set_ui_mode(target)
            except Exception as exc:
                logger.warning(f"on_set_ui_mode callback error: {exc}")
        self.ui_mode = normalize_ui_mode(target)
        return {"mode": self.ui_mode}

    def toggle_ui_mode(self) -> dict[str, Any]:
        """Toggle UI mode between 'window' and 'overlay'."""
        if self._on_toggle_ui_mode is not None:
            try:
                target = self._on_toggle_ui_mode()
                self.ui_mode = normalize_ui_mode(target)
                return {"mode": self.ui_mode}
            except Exception as exc:
                logger.warning(f"on_toggle_ui_mode callback error: {exc}")
        next_mode = MODE_WINDOW if self.ui_mode == MODE_OVERLAY else MODE_OVERLAY
        return self.set_ui_mode(next_mode)

    def set_llm_provider(self, provider: str) -> dict[str, Any]:
        """Update the active LLM provider ('hybrid' or 'ollama')."""
        if self._on_set_llm_provider is not None:
            try:
                return dict(self._on_set_llm_provider(str(provider)) or {})
            except Exception as exc:
                logger.warning(f"on_set_llm_provider callback error: {exc}")
        return self.get_settings()

    def set_character(self, character_id: str) -> dict[str, Any]:
        """Switch the active Live2D character, expression mode, and TTS profile."""
        target = str(character_id or "").strip().lower()
        settings: dict[str, Any] = {}
        if self._on_set_character is not None:
            try:
                settings = dict(self._on_set_character(target) or {})
            except Exception as exc:
                logger.warning(f"on_set_character callback error: {exc}")
        self.active_character = str(settings.get("active_character") or target)
        return {
            "settings": settings or self.get_settings(),
            "character": self._active_profile_payload(),
            "characters": list_public_profiles(),
        }

    def _resolve_brain(self):
        for attr in ('brain', '_brain'):
            b = getattr(self, attr, None)
            if b is not None and hasattr(b, 'get_gemini_config'):
                return b
        from core.llm import get_active_brain
        b = get_active_brain()
        if b is not None:
            return b
        raise RuntimeError('CharacterBrain tidak ditemukan pada JS API bridge.')

    def get_gemini_config(self) -> dict:
        return self._resolve_brain().get_gemini_config()

    def set_gemini_config(self, api_key: str | None = None, model: str | None = None, persist: bool = True) -> dict:
        brain = self._resolve_brain()
        cfg = brain.set_gemini_config(api_key=api_key, model=model, persist=persist)
        cfg['llm_status'] = brain.get_llm_status()
        return cfg

    def test_gemini_connection(self) -> dict:
        return self._resolve_brain().test_gemini_connection()

    def get_piper_onnx_status(self) -> dict:
        from core.piper_engine import get_onnx_tts_manager
        return get_onnx_tts_manager().get_status()

    def select_piper_onnx_model(self, model_id: str) -> dict:
        from core.piper_engine import get_onnx_tts_manager
        return get_onnx_tts_manager().select_model(model_id)

    def download_piper_onnx_model(self, model_id: str) -> dict:
        from core.piper_engine import get_onnx_tts_manager
        return get_onnx_tts_manager().download_preset(model_id)

    def set_tts_piper_mode(self, enabled: bool) -> dict:
        import os
        os.environ['VTUBER_TTS_PIPER'] = '1' if enabled else '0'
        from core.piper_engine import get_onnx_tts_manager
        return {'ok': True, 'piper': enabled, 'status': get_onnx_tts_manager().get_status()}

    def test_piper_onnx_voice(self) -> dict:
        import base64
        from core.piper_engine import get_onnx_tts_manager
        mgr = get_onnx_tts_manager()
        wav = mgr.synthesize_wav('こんにちは、今日もよろしくね！', 'Halo, senang bisa ngobrol sama kamu hari ini!')
        if not wav:
            return {'ok': False, 'message': 'Model ONNX belum diunduh atau gagal dimuat.'}
        return {'ok': True, 'audio_b64': base64.b64encode(wav).decode('ascii')}


    def save_stage_background(self, filename: str, data_url: str) -> dict:
        import base64, time
        from pathlib import Path
        bg_dir = Path('resources/web/user_backgrounds')
        bg_dir.mkdir(parents=True, exist_ok=True)
        if ',' not in data_url:
            raise ValueError('Format data gambar tidak valid.')
        header, b64 = data_url.split(',', 1)
        ext = '.png'
        if 'image/jpeg' in header or 'image/jpg' in header:
            ext = '.jpg'
        elif 'image/webp' in header:
            ext = '.webp'
        elif 'image/gif' in header:
            ext = '.gif'
        safe_stem = ''.join(c for c in Path(filename).stem if c.isalnum() or c in ('-', '_'))[:28] or 'bg'
        out_name = f'{safe_stem}_{int(time.time())}{ext}'
        (bg_dir / out_name).write_bytes(base64.b64decode(b64))
        return {'ok': True, 'url': f'user_backgrounds/{out_name}', 'name': Path(filename).stem[:24] or out_name}

    def delete_stage_background(self, rel_url: str) -> dict:
        from pathlib import Path
        if rel_url.startswith('user_backgrounds/'):
            target = Path('resources/web') / Path(rel_url).name
            target = Path('resources/web/user_backgrounds') / Path(rel_url).name
            if target.exists() and target.is_file():
                target.unlink()
        return {'ok': True}

    def set_tts_mode(self, mode: Any) -> dict[str, Any]:
        """Switch TTS mode between active speech engine and 'subtitle-only'."""
        if self._on_set_tts_mode is not None:
            try:
                return dict(self._on_set_tts_mode(mode) or {})
            except Exception as exc:
                logger.warning(f"on_set_tts_mode callback error: {exc}")
        return self.get_settings()

    def set_screen_vision(self, enabled: bool) -> dict[str, Any]:
        """Enable or disable On-Demand Screen Vision."""
        if self._on_set_vision is not None:
            try:
                return dict(self._on_set_vision(bool(enabled)) or {})
            except Exception as exc:
                logger.warning(f"on_set_vision callback error: {exc}")
        return self.get_settings()

    def set_speech_speed(self, speed: float) -> dict[str, Any]:
        """Update TTS speech speed multiplier (0.8 - 1.2)."""
        if self._on_set_speech_speed is not None:
            try:
                return dict(self._on_set_speech_speed(float(speed)) or {})
            except Exception as exc:
                logger.warning(f"on_set_speech_speed callback error: {exc}")
        return self.get_settings()

    def send_chat_message(self, text: str) -> dict[str, Any]:
        """Submit a user text chat message from the Windowed chat input box."""
        clean = str(text or "").strip()
        if not clean:
            return {"accepted": False}
        if self._on_send_message is not None:
            try:
                accepted = bool(self._on_send_message(clean))
                return {"accepted": accepted}
            except Exception as exc:
                logger.warning(f"on_send_message callback error: {exc}")
                return {"accepted": False}
        return {"accepted": False}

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
    Manages the PyWebView Edge WebView2 window across two live UI modes:
      - Windowed / Studio Mode ('window'): resizable framed desktop dashboard
      - Character-Only Overlay Mode ('overlay'): frameless, transparent, always-on-top corner widget
    """

    def __init__(
        self,
        avatar: Optional[AvatarController] = None,
        on_toggle_mute: Optional[Callable[[bool], None]] = None,
        on_stop_speaking: Optional[Callable[[], None]] = None,
        on_close: Optional[Callable[[], None]] = None,
        title: str = "Jane Doe — 2D VTuber AI Assistant",
        *,
        initial_mode: Optional[str] = None,
        on_mode_changed: Optional[Callable[[str], None]] = None,
        on_get_settings: Optional[Callable[[], dict[str, Any]]] = None,
        on_set_llm_provider: Optional[Callable[[str], dict[str, Any]]] = None,
        on_set_tts_mode: Optional[Callable[[Any], dict[str, Any]]] = None,
        on_set_vision: Optional[Callable[[bool], dict[str, Any]]] = None,
        on_set_speech_speed: Optional[Callable[[float], dict[str, Any]]] = None,
        on_send_message: Optional[Callable[[str], bool]] = None,
        on_set_character: Optional[Callable[[str], dict[str, Any]]] = None,
    ) -> None:
        self.avatar: AvatarController = avatar or AvatarController()
        self.title: str = title

        # Read window geometry & mode settings from environment
        env_mode = _env_str("UI_MODE", MODE_WINDOW)
        self.ui_mode: str = normalize_ui_mode(initial_mode if initial_mode is not None else env_mode)

        self.overlay_width: int = max(240, _env_int("OVERLAY_WIDTH", 360))
        self.overlay_height: int = max(280, _env_int("OVERLAY_HEIGHT", 520))
        self.studio_width: int = max(760, _env_int("STUDIO_WIDTH", 1120))
        self.studio_height: int = max(520, _env_int("STUDIO_HEIGHT", 700))

        # Preserve legacy width/height attributes for compatibility
        self.width: int = self.overlay_width if self.ui_mode == MODE_OVERLAY else self.studio_width
        self.height: int = self.overlay_height if self.ui_mode == MODE_OVERLAY else self.studio_height
        self.always_on_top: bool = _env_bool("WINDOW_ALWAYS_ON_TOP", True)
        self.window_on_top: bool = _env_bool("STUDIO_ALWAYS_ON_TOP", False)
        self.avatar_model_raw: str = _env_str("AVATAR_MODEL_PATH", "")

        # Profil karakter aktif (Live2D + ekspresi + suara TTS).
        try:
            active_profile = get_profile(_env_str("CHARACTER_PROFILE", "") or None)
        except Exception as exc:  # pragma: no cover - defensive
            logger.warning(f"Gagal memuat profil karakter: {exc}")
            active_profile = None
        self.active_character: str = active_profile.profile_id if active_profile else ""
        if active_profile is not None and not self.avatar_model_raw:
            detected = active_profile.model_path()
            if detected is not None:
                self.avatar_model_raw = str(detected)

        # Tahap 7: Cursor tracking
        self.cursor_tracking_enabled: bool = _env_bool("ENABLE_CURSOR_TRACKING", True)
        self._visible_event = threading.Event()
        self._visible_event.set()
        self._cursor_tracker: Optional[_CursorTracker] = None

        # Dual-mode geometry & WinForms tracking
        self._mode_lock = threading.RLock()
        self._saved_window_geometry: Optional[tuple[int, int, int, int]] = None
        self._saved_window_maximized: bool = False
        self._saved_overlay_pos: Optional[tuple[int, int]] = None
        self._orig_back_color: Any = None
        self._on_mode_changed = on_mode_changed

        self._on_close_cb = on_close
        self._close_notified = False
        self._close_lock = threading.Lock()
        self._server: Optional[_ThreadingStaticServer] = None
        self._server_thread: Optional[threading.Thread] = None
        self._port: int = 0

        model_url = self._resolve_model_url(self.avatar_model_raw)
        if not model_url and active_profile is not None:
            # Profil menentukan path kanonis walau file belum tersedia; frontend
            # akan jatuh ke avatar Canvas 2D tanpa memuat model lama.
            model_url = active_profile.model_server_url()
        self.api = JsApi(
            avatar=self.avatar,
            model_url=model_url,
            on_toggle_mute=on_toggle_mute,
            on_stop_speaking=on_stop_speaking,
            on_close=self._notify_close_once,
            ui_mode=self.ui_mode,
            on_set_ui_mode=self.set_ui_mode,
            on_toggle_ui_mode=self.toggle_ui_mode,
            on_get_settings=on_get_settings,
            on_set_llm_provider=on_set_llm_provider,
            on_set_tts_mode=on_set_tts_mode,
            on_set_vision=on_set_vision,
            on_set_speech_speed=on_set_speech_speed,
            on_send_message=on_send_message,
            active_character=self.active_character,
            on_set_character=on_set_character,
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

    def _get_primary_screen_size(self) -> tuple[int, int]:
        """Return primary monitor logical (width, height), with safe fallback."""
        try:
            screens = webview.screens
            if screens:
                primary = screens[0]
                return max(640, int(primary.width)), max(480, int(primary.height))
        except Exception as e:
            logger.debug(f"Failed to query screen dimensions: {e}")
        return 1920, 1080

    def _compute_bottom_right_position(
        self,
        margin_x: int = 20,
        margin_y: int = 52,
        width: Optional[int] = None,
        height: Optional[int] = None,
    ) -> tuple[int, int]:
        """Compute bottom-right corner position for Overlay Mode."""
        w = int(width if width is not None else self.overlay_width)
        h = int(height if height is not None else self.overlay_height)
        sw, sh = self._get_primary_screen_size()
        pos_x = max(0, sw - w - margin_x)
        pos_y = max(0, sh - h - margin_y)
        return pos_x, pos_y

    def _compute_studio_default_geometry(self) -> tuple[int, int, int, int]:
        """Compute centered default geometry (x, y, width, height) for Windowed Mode."""
        sw, sh = self._get_primary_screen_size()
        w = min(self.studio_width, max(760, sw - 64))
        h = min(self.studio_height, max(500, sh - 80))
        x = max(0, (sw - w) // 2)
        y = max(0, (sh - h) // 2)
        return x, y, w, h

    def _capture_current_geometry(self) -> tuple[Optional[tuple[int, int, int, int]], bool]:
        """Capture logical (x, y, width, height) and maximized state from the active window."""
        win = self.window
        if win is None:
            return None, False

        form = getattr(win, "native", None)
        if form is not None:
            holder: dict[str, Any] = {"geo": None, "max": False}

            def _read() -> None:
                try:
                    import System.Windows.Forms as WinForms  # type: ignore

                    scale = float(getattr(form, "_scale", 1.0) or 1.0)
                    if scale <= 0:
                        scale = 1.0
                    is_max = form.WindowState == WinForms.FormWindowState.Maximized
                    holder["max"] = bool(is_max)
                    if is_max:
                        rb = form.RestoreBounds
                        gx, gy, gw, gh = rb.X, rb.Y, rb.Width, rb.Height
                    else:
                        gx, gy, gw, gh = form.Location.X, form.Location.Y, form.Width, form.Height
                    lw = max(1, int(round(gw / scale)))
                    lh = max(1, int(round(gh / scale)))
                    lx = int(round(gx / scale))
                    ly = int(round(gy / scale))
                    holder["geo"] = (lx, ly, lw, lh)
                except Exception as exc:
                    logger.debug(f"Native geometry read fallback: {exc}")

            try:
                from System import Action  # type: ignore

                if getattr(form, "InvokeRequired", False):
                    form.Invoke(Action(_read))
                else:
                    _read()
            except Exception:
                _read()

            if holder["geo"] is not None:
                return holder["geo"], bool(holder["max"])

        geo = _window_geometry(win)
        if geo is None:
            return None, False
        x, y, w, h = geo
        return (int(round(x)), int(round(y)), max(1, int(round(w))), max(1, int(round(h)))), False

    def _apply_native_mode(
        self,
        target_mode: str,
        geometry: tuple[int, int, int, int],
        *,
        maximized: bool = False,
    ) -> None:
        """
        Update native WinForms border, transparency, TopMost, and geometry in place
        without destroying or reloading the WebView2/Live2D instance.
        """
        win = self.window
        if win is None:
            return

        gx, gy, gw, gh = geometry
        is_overlay = target_mode == MODE_OVERLAY
        topmost = True if is_overlay else bool(self.window_on_top)

        try:
            win.frameless = is_overlay
        except Exception:
            pass
        try:
            win.resizable = not is_overlay
        except Exception:
            pass
        try:
            win.on_top = topmost
        except Exception:
            pass

        form = getattr(win, "native", None)
        if form is None:
            # Duck-typed / mock window fallback for headless tests
            try:
                win.resize(int(gw), int(gh))
            except Exception as exc:
                logger.debug(f"window.resize() warning: {exc}")
            try:
                win.move(int(gx), int(gy))
            except Exception as exc:
                logger.debug(f"window.move() warning: {exc}")
            return

        def _update_form() -> None:
            import System.Drawing as Drawing  # type: ignore
            import System.Windows.Forms as WinForms  # type: ignore

            scale = float(getattr(form, "_scale", 1.0) or 1.0)
            if scale <= 0:
                scale = 1.0
            if self._orig_back_color is None:
                self._orig_back_color = form.BackColor

            hwnd = form.Handle.ToInt32()
            x_phys = int(round(gx * scale))
            y_phys = int(round(gy * scale))
            w_phys = max(1, int(round(gw * scale)))
            h_phys = max(1, int(round(gh * scale)))

            if is_overlay:
                if form.WindowState != WinForms.FormWindowState.Normal:
                    form.WindowState = WinForms.FormWindowState.Normal
                form.MinimumSize = Drawing.Size(int(240 * scale), int(300 * scale))
                form.FormBorderStyle = getattr(WinForms.FormBorderStyle, "None")
                form.MaximizeBox = False
                form.MinimizeBox = False
                form.TopMost = True

                # True per-pixel alpha transparency via DWM + WebView2 DefaultBackgroundColor
                browser_obj = getattr(form, "browser", None)
                wb_ctrl = getattr(browser_obj, "webview", None) if browser_obj is not None else None
                for target in (browser_obj, wb_ctrl, getattr(form, "webview", None)):
                    if target is not None and hasattr(target, "DefaultBackgroundColor"):
                        try:
                            target.DefaultBackgroundColor = Drawing.Color.Transparent
                        except Exception:
                            pass
                form.BackColor = Drawing.Color.Black
                try:
                    import ctypes
                    GWL_EXSTYLE = -20
                    WS_EX_LAYERED = 0x00080000
                    ex_style = ctypes.windll.user32.GetWindowLongW(hwnd, GWL_EXSTYLE)
                    if ex_style & WS_EX_LAYERED:
                        ctypes.windll.user32.SetWindowLongW(hwnd, GWL_EXSTYLE, ex_style & ~WS_EX_LAYERED)

                    class _MARGINS(ctypes.Structure):
                        _fields_ = [
                            ("cxLeftWidth", ctypes.c_int),
                            ("cxRightWidth", ctypes.c_int),
                            ("cyTopHeight", ctypes.c_int),
                            ("cyBottomHeight", ctypes.c_int),
                        ]

                    margins = _MARGINS(-1, -1, -1, -1)
                    ctypes.windll.dwmapi.DwmExtendFrameIntoClientArea(int(hwnd), ctypes.byref(margins))
                except Exception as exc:
                    logger.debug(f"DWM alpha transparency warning: {exc}")

                _dwm_set_window_attr(hwnd, 33, 1)
                _dwm_set_window_attr(hwnd, 34, 0xFFFFFFFE)
                _win32_set_window_pos(
                    hwnd,
                    topmost=True,
                    x=x_phys,
                    y=y_phys,
                    width=w_phys,
                    height=h_phys,
                    activate=True,
                )
            else:
                try:
                    import ctypes
                    GWL_EXSTYLE = -20
                    WS_EX_LAYERED = 0x00080000
                    ex_style = ctypes.windll.user32.GetWindowLongW(hwnd, GWL_EXSTYLE)
                    if ex_style & WS_EX_LAYERED:
                        ctypes.windll.user32.SetWindowLongW(hwnd, GWL_EXSTYLE, ex_style & ~WS_EX_LAYERED)

                    class _MARGINS(ctypes.Structure):
                        _fields_ = [
                            ("cxLeftWidth", ctypes.c_int),
                            ("cxRightWidth", ctypes.c_int),
                            ("cyTopHeight", ctypes.c_int),
                            ("cyBottomHeight", ctypes.c_int),
                        ]

                    margins = _MARGINS(0, 0, 0, 0)
                    ctypes.windll.dwmapi.DwmExtendFrameIntoClientArea(int(hwnd), ctypes.byref(margins))
                except Exception:
                    pass
                bg = Drawing.ColorTranslator.FromHtml(STUDIO_BG_HEX)
                browser_obj = getattr(form, "browser", None)
                wb_ctrl = getattr(browser_obj, "webview", None) if browser_obj is not None else None
                for target in (browser_obj, wb_ctrl, getattr(form, "webview", None)):
                    if target is not None and hasattr(target, "DefaultBackgroundColor"):
                        try:
                            target.DefaultBackgroundColor = bg
                        except Exception:
                            pass
                form.BackColor = bg

                if form.WindowState != WinForms.FormWindowState.Normal:
                    form.WindowState = WinForms.FormWindowState.Normal
                form.FormBorderStyle = WinForms.FormBorderStyle.Sizable
                form.MaximizeBox = True
                form.MinimizeBox = True
                form.MinimumSize = Drawing.Size(int(760 * scale), int(500 * scale))
                form.TopMost = topmost

                _dwm_set_window_attr(hwnd, 33, 0)
                _dwm_set_window_attr(hwnd, 34, 0xFFFFFFFF)
                _win32_set_window_pos(
                    hwnd,
                    topmost=topmost,
                    x=x_phys,
                    y=y_phys,
                    width=w_phys,
                    height=h_phys,
                    activate=True,
                )
                if maximized:
                    form.WindowState = WinForms.FormWindowState.Maximized

        try:
            from System import Action  # type: ignore

            if getattr(form, "InvokeRequired", False):
                form.Invoke(Action(_update_form))
            else:
                _update_form()
        except Exception as exc:
            logger.warning(f"Native mode switch fallback ({target_mode}): {exc}")
            try:
                win.resize(int(gw), int(gh))
                win.move(int(gx), int(gy))
            except Exception:
                pass

    def set_ui_mode(self, mode: str) -> str:
        """
        Centralized UI mode transition controller ('window' <-> 'overlay').
        Saves Windowed geometry before entering Overlay Mode and restores it when returning.
        """
        target = normalize_ui_mode(mode)
        with self._mode_lock:
            prev_mode = self.ui_mode

            if target == MODE_OVERLAY:
                if prev_mode == MODE_WINDOW and self.window is not None:
                    geo, is_max = self._capture_current_geometry()
                    if geo is not None:
                        self._saved_window_geometry = geo
                        self._saved_window_maximized = is_max

                if self._saved_overlay_pos is not None:
                    ox, oy = self._saved_overlay_pos
                    sw, sh = self._get_primary_screen_size()
                    ox = max(0, min(ox, max(0, sw - self.overlay_width)))
                    oy = max(0, min(oy, max(0, sh - self.overlay_height)))
                else:
                    ox, oy = self._compute_bottom_right_position(
                        width=self.overlay_width,
                        height=self.overlay_height,
                    )
                target_geo = (ox, oy, self.overlay_width, self.overlay_height)
                target_max = False
            else:
                if prev_mode == MODE_OVERLAY and self.window is not None:
                    cur_geo, _ = self._capture_current_geometry()
                    if cur_geo is not None:
                        self._saved_overlay_pos = (cur_geo[0], cur_geo[1])

                if self._saved_window_geometry is not None:
                    target_geo = self._saved_window_geometry
                    target_max = self._saved_window_maximized
                else:
                    target_geo = self._compute_studio_default_geometry()
                    target_max = False

            self.ui_mode = target
            self.api.ui_mode = target
            self.width = int(target_geo[2])
            self.height = int(target_geo[3])

        logger.info(f"Switching UI mode: {prev_mode} -> {target} | geometry={target_geo}")

        if target == MODE_OVERLAY:
            # Update DOM first so sidebars collapse before shrinking the native window
            self.avatar.set_ui_mode(MODE_OVERLAY)
            self._apply_native_mode(MODE_OVERLAY, target_geo, maximized=False)
        else:
            self._apply_native_mode(MODE_WINDOW, target_geo, maximized=target_max)
            self.avatar.set_ui_mode(MODE_WINDOW)

        self._visible_event.set()
        if self._on_mode_changed is not None:
            try:
                self._on_mode_changed(target)
            except Exception as exc:
                logger.debug(f"on_mode_changed callback error: {exc}")
        return target

    def toggle_ui_mode(self) -> str:
        """Toggle between Windowed Mode and Character-Only Overlay Mode."""
        next_mode = MODE_WINDOW if self.ui_mode == MODE_OVERLAY else MODE_OVERLAY
        return self.set_ui_mode(next_mode)

    def create(self, on_ready: Optional[Callable[[], None]] = None) -> Any:
        """Create the PyWebView window and attach lifecycle event handlers."""
        port = self._start_static_server()
        url = f"http://127.0.0.1:{port}/web/index.html"

        if self.ui_mode == MODE_OVERLAY:
            init_w, init_h = self.overlay_width, self.overlay_height
            pos_x, pos_y = self._compute_bottom_right_position(width=init_w, height=init_h)
            frameless = True
            resizable = False
            on_top = self.always_on_top
        else:
            pos_x, pos_y, init_w, init_h = self._compute_studio_default_geometry()
            self._saved_window_geometry = (pos_x, pos_y, init_w, init_h)
            frameless = False
            resizable = True
            on_top = self.window_on_top

        self.width = init_w
        self.height = init_h

        logger.info(
            f"Creating PyWebView window ({self.ui_mode} mode): {init_w}x{init_h} "
            f"at ({pos_x}, {pos_y}) | frameless={frameless} | on_top={on_top}"
        )

        self.window = webview.create_window(
            title=self.title,
            url=url,
            js_api=self.api,
            width=init_w,
            height=init_h,
            x=pos_x,
            y=pos_y,
            resizable=resizable,
            frameless=frameless,
            easy_drag=False,
            shadow=False,
            transparent=(self.ui_mode == MODE_OVERLAY),
            on_top=on_top,
            min_size=(240, 300),
            background_color=STUDIO_BG_HEX,
        )

        self.api.set_window(self.window)
        self.avatar.attach_window(self.window)

        def _on_shown() -> None:
            pass

        def _on_loaded() -> None:
            # Note: `mark_ready()` is invoked by avatar.js (`JsApi.on_avatar_ready`)
            # once the Live2D model and expressions finish loading.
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
            self._notify_close_once()

        self.window.events.shown += _on_shown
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
        """Reset window bounds to the current mode's default footprint and show the window."""
        if self.window is None:
            return
        if self.ui_mode == MODE_OVERLAY:
            self._saved_overlay_pos = None
            pos_x, pos_y = self._compute_bottom_right_position(
                margin_x=margin_x,
                margin_y=margin_y,
                width=self.overlay_width,
                height=self.overlay_height,
            )
            self._apply_native_mode(
                MODE_OVERLAY,
                (pos_x, pos_y, self.overlay_width, self.overlay_height),
                maximized=False,
            )
        else:
            geo = self._compute_studio_default_geometry()
            self._saved_window_geometry = geo
            self._saved_window_maximized = False
            self._apply_native_mode(MODE_WINDOW, geo, maximized=False)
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

    def _notify_close_once(self) -> None:
        with self._close_lock:
            if self._close_notified:
                return
            self._close_notified = True
        if self._on_close_cb is not None:
            try:
                self._on_close_cb()
            except Exception as exc:
                logger.debug(f"on_close callback warning: {exc}")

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
    title: str = "Jane Doe — 2D VTuber AI Assistant",
    on_toggle_mute: Optional[Callable[[bool], None]] = None,
    on_stop_speaking: Optional[Callable[[], None]] = None,
    on_close: Optional[Callable[[], None]] = None,
    initial_mode: str = MODE_OVERLAY,
) -> DesktopAppWindow:
    """
    Create and configure a DesktopAppWindow (defaulting to transparent frameless
    overlay mode for Stage 5 integration compatibility).
    """
    controller = avatar if avatar is not None else AvatarController(backend="pywebview")

    app = DesktopAppWindow(
        avatar=controller,
        on_toggle_mute=on_toggle_mute,
        on_stop_speaking=on_stop_speaking,
        on_close=on_close,
        title=title,
        initial_mode=initial_mode,
    )
    app.create(on_ready=on_ready)
    return app


# ---------------------------------------------------------------------------
# Alias kompatibel: nama `JsApiBridge` (jembatan API JS <-> Python)
# ---------------------------------------------------------------------------

# Requirement Tahap 6 menyebut "jembatan API (JsApiBridge)"; implementasi
# konkretnya adalah `JsApi`. Alias ini menjaga kedua nama tetap bisa dipakai.
JsApiBridge = JsApi
