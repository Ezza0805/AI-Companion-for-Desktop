"""
ui/hotkeys.py — Global Hotkeys Windows via `RegisterHotKey` (ctypes) — Tahap 7
=============================================================================
Daftarkan pintasan global Windows (`RegisterHotKey` melalui `ctypes.windll.user32`)
pada *thread pesan Windows khusus* agar bekerja saat aplikasi/game lain fokus,
kompatibel PyInstaller `.exe`, **tanpa memerlukan hak administrator**.

Default (dapat dikustomisasi lewat `.env`, format `modifier+key`):
  - `Alt+M` : toggle mute / unmute mikrofon
  - `Alt+S` : stop speaking (interupsi cepat)
  - `Alt+H` : show / hide jendela avatar

Push-to-Talk opsional `PTT_MODE=true` + `PTT_HOTKEY` (default `alt+space`):
mic hanya merekam selama tombol ditekan (hold-to-talk); rilis -> berhenti.

Fungsi:
  - `parse_hotkey(spec) -> (modifiers, virtual_key_code)`
  - `HotkeyManager.start()` / `HotkeyManager.stop()`

Graceful bila bukan Windows (`os.name != "nt"`): no-op.
"""

from __future__ import annotations

import ctypes
import os
import threading
from typing import Callable, Optional

from loguru import logger

# ---------------------------------------------------------------------------
# Konstanta Win32
# ---------------------------------------------------------------------------

MOD_ALT = 0x0001
MOD_CONTROL = 0x0002
MOD_SHIFT = 0x0004
MOD_WIN = 0x0008
MOD_NOREPEAT = 0x4000

WM_HOTKEY = 0x0312
WM_QUIT = 0x0012
PM_REMOVE = 0x0001

# id hotkey internal
ID_TOGGLE_MUTE = 1
ID_STOP_SPEAKING = 2
ID_TOGGLE_WINDOW = 3
ID_PTT = 4
ID_TOGGLE_MODE = 5

# Virtual-Key mapping (nama -> VK_*)
VK_MAP: dict[str, int] = {
    "backspace": 0x08, "tab": 0x09, "enter": 0x0D, "return": 0x0D,
    "shift": 0x10, "ctrl": 0x11, "control": 0x11, "alt": 0x12, "menu": 0x12,
    "pause": 0x13, "capslock": 0x14, "esc": 0x1B, "escape": 0x1B, "space": 0x20,
    "pageup": 0x21, "pgup": 0x21, "pagedown": 0x22, "pgdn": 0x22,
    "end": 0x23, "home": 0x24, "left": 0x25, "up": 0x26, "right": 0x27, "down": 0x28,
    "printscreen": 0x2C, "insert": 0x2D, "ins": 0x2D, "delete": 0x2E, "del": 0x2E,
    "win": 0x5B, "windows": 0x5B, "super": 0x5B, "meta": 0x5B,
    "numlock": 0x90, "scrolllock": 0x91,
    ";": 0xBA, "=": 0xBB, ",": 0xBC, "-": 0xBD, ".": 0xBE, "/": 0xBF,
    "`": 0xC0, "[": 0xDB, "\\": 0xDC, "]": 0xDD, "'": 0xDE,
}
# F1..F24
for _i in range(1, 25):
    VK_MAP[f"f{_i}"] = 0x70 + _i - 1

_MOD_ALIASES = {
    "alt": MOD_ALT, "altleft": MOD_ALT, "altright": MOD_ALT, "menu": MOD_ALT,
    "ctrl": MOD_CONTROL, "control": MOD_CONTROL, "ctrlleft": MOD_CONTROL, "ctrlright": MOD_CONTROL,
    "shift": MOD_SHIFT, "shiftleft": MOD_SHIFT, "shiftright": MOD_SHIFT,
    "win": MOD_WIN, "windows": MOD_WIN, "super": MOD_WIN, "meta": MOD_WIN, "cmd": MOD_WIN,
}


def _key_to_vk(key: str) -> Optional[int]:
    k = key.strip().lower()
    if not k:
        return None
    if k in VK_MAP:
        return VK_MAP[k]
    if len(k) == 1:
        ch = k.upper()
        if ch.isalnum():
            return ord(ch)
    # nama khusus tanpa prefix VK_
    return None


def parse_hotkey(spec: str) -> tuple[int, Optional[int]]:
    """
    Parse `modifier+key` -> `(modifiers_mask, virtual_key_code)`.

    Contoh: `"alt+m"` -> `(MOD_ALT, ord('M'))`; `"ctrl+shift+s"` ->
    `(MOD_CONTROL|MOD_SHIFT, ord('S'))`; `"alt+space"` -> `(MOD_ALT, 0x20)`.
    Bagian key = bagian terakhir; sisanya modifier. `MOD_NOREPEAT` ditambahkan.
    """
    parts = [p.strip().lower() for p in str(spec or "").split("+") if p.strip()]
    modifiers = MOD_NOREPEAT
    key: Optional[str] = None
    for part in parts:
        if part in _MOD_ALIASES:
            modifiers |= _MOD_ALIASES[part]
        else:
            key = part  # bagian non-modifier terakhir = key
    vk = _key_to_vk(key) if key else None
    return modifiers, vk


def _format_hotkey(spec: str) -> str:
    return spec.strip()


# ---------------------------------------------------------------------------
# HotkeyManager
# ---------------------------------------------------------------------------

class HotkeyManager:
    """Kelola registrasi global hotkeys pada thread pesan Windows khusus."""

    def __init__(
        self,
        on_toggle_mute: Optional[Callable[[], None]] = None,
        on_stop_speaking: Optional[Callable[[], None]] = None,
        on_toggle_window: Optional[Callable[[], None]] = None,
        on_ptt: Optional[Callable[[bool], None]] = None,
        hotkey_toggle_mute: str = "alt+m",
        hotkey_stop_speaking: str = "alt+s",
        hotkey_toggle_window: str = "alt+h",
        ptt_mode: bool = False,
        ptt_hotkey: str = "alt+space",
        on_toggle_mode: Optional[Callable[[], None]] = None,
        hotkey_toggle_mode: str = "ctrl+shift+o",
    ) -> None:
        self.on_toggle_mute = on_toggle_mute
        self.on_stop_speaking = on_stop_speaking
        self.on_toggle_window = on_toggle_window
        self.on_ptt = on_ptt
        self.on_toggle_mode = on_toggle_mode

        self.hotkey_toggle_mute = hotkey_toggle_mute
        self.hotkey_stop_speaking = hotkey_stop_speaking
        self.hotkey_toggle_window = hotkey_toggle_window
        self.ptt_mode = bool(ptt_mode)
        self.ptt_hotkey = ptt_hotkey
        self.hotkey_toggle_mode = hotkey_toggle_mode

        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._registered: list[int] = []
        self._ptt_vk: Optional[int] = None

    # ------------------------------------------------------------------

    def start(self) -> None:
        """Mulai thread pesan Windows + registrasi hotkeys. No-op di non-Windows."""
        if os.name != "nt":
            logger.info("Global hotkeys hanya Windows; dilewati.")
            return
        if not hasattr(ctypes, "windll"):
            logger.warning("ctypes.windll tidak tersedia; hotkeys dilewati.")
            return
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._message_loop, name="vtuber-hotkeys", daemon=True)
        self._thread.start()
        logger.info("Global hotkeys aktif.")

    def stop(self) -> None:
        """Unregister hotkeys + hentikan thread pesan."""
        self._stop_event.set()
        self._unregister_all()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None

    # ------------------------------------------------------------------

    def _register(self, user32, hotkey_id: int, spec: str) -> None:
        mods, vk = parse_hotkey(spec)
        if vk is None:
            logger.warning(f"Hotkey '{spec}' tidak valid (tidak ada key); dilewati.")
            return
        try:
            ok = user32.RegisterHotKey(None, hotkey_id, mods, vk)
            if ok:
                self._registered.append(hotkey_id)
                logger.debug(f"RegisterHotKey ok: id={hotkey_id} '{spec}' mods={mods} vk={vk}")
            else:
                logger.warning(f"RegisterHotKey GAGAL untuk '{spec}' (mungkin sudah dipakai app lain).")
        except Exception as e:
            logger.warning(f"RegisterHotKey error '{spec}': {e}")

    def _unregister_all(self) -> None:
        if os.name != "nt" or not hasattr(ctypes, "windll"):
            self._registered.clear()
            return
        try:
            user32 = ctypes.windll.user32
            for hid in list(self._registered):
                try:
                    user32.UnregisterHotKey(None, hid)
                except Exception:
                    pass
        finally:
            self._registered.clear()

    def _message_loop(self) -> None:
        user32 = ctypes.windll.user32
        from ctypes import wintypes

        # registrasi DI thread pesan ini
        self._register(user32, ID_TOGGLE_MUTE, self.hotkey_toggle_mute)
        self._register(user32, ID_STOP_SPEAKING, self.hotkey_stop_speaking)
        self._register(user32, ID_TOGGLE_WINDOW, self.hotkey_toggle_window)
        self._register(user32, ID_TOGGLE_MODE, self.hotkey_toggle_mode)
        if self.ptt_mode:
            self._register(user32, ID_PTT, self.ptt_hotkey)
            _m, self._ptt_vk = parse_hotkey(self.ptt_hotkey)

        msg = wintypes.MSG()
        while not self._stop_event.is_set():
            try:
                has_msg = user32.PeekMessageW(ctypes.byref(msg), None, 0, 0, PM_REMOVE)
            except Exception:
                has_msg = 0
            if has_msg:
                if msg.message == WM_HOTKEY:
                    self._dispatch(int(msg.wParam))
                # (WM_QUIT ditangani via _stop_event)
            else:
                self._stop_event.wait(0.01)

    def _dispatch(self, hotkey_id: int) -> None:
        try:
            if hotkey_id == ID_TOGGLE_MUTE:
                if self.on_toggle_mute:
                    self.on_toggle_mute()
            elif hotkey_id == ID_STOP_SPEAKING:
                if self.on_stop_speaking:
                    self.on_stop_speaking()
            elif hotkey_id == ID_TOGGLE_WINDOW:
                if self.on_toggle_window:
                    self.on_toggle_window()
            elif hotkey_id == ID_TOGGLE_MODE:
                if self.on_toggle_mode:
                    self.on_toggle_mode()
            elif hotkey_id == ID_PTT:
                self._ptt_press()
        except Exception as e:
            logger.warning(f"hotkey dispatch error id={hotkey_id}: {e}")

    # ------------------------------------------------------------------
    # Push-to-Talk (hold-to-talk)
    # ------------------------------------------------------------------

    def _ptt_press(self) -> None:
        """PTT key down: aktifkan recording; tunggu rilis key -> nonaktif."""
        if self.on_ptt:
            try:
                self.on_ptt(True)
            except Exception as e:
                logger.debug(f"on_ptt(True) error: {e}")

        vk = self._ptt_vk
        user32 = ctypes.windll.user32
        # deteksi key-up (hold-to-talk) via GetAsyncKeyState
        if vk is not None:
            try:
                while not self._stop_event.is_set():
                    pressed = bool(user32.GetAsyncKeyState(vk) & 0x8000)
                    if not pressed:
                        break
                    self._stop_event.wait(0.01)
            except Exception:
                pass

        if self.on_ptt:
            try:
                self.on_ptt(False)
            except Exception as e:
                logger.debug(f"on_ptt(False) error: {e}")
