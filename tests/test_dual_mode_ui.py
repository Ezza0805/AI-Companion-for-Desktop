"""
tests/test_dual_mode_ui.py — Dual-Mode Studio / Overlay UI & Controls Tests
==========================================================================
Validates:
  1. Single-canvas dual-mode architecture (HTML/CSS/JS structure & ResizeObserver)
  2. Native window mode transitions & geometry save/restore (DesktopAppWindow & JsApi)
  3. Synchronized triggers across JsApi, Global Hotkey (Ctrl+Shift+O), and SystemTray
  4. Settings controls & text chat input queue wiring in VTuberAssistant / CharacterBrain
"""

from __future__ import annotations

import asyncio
import queue
import re
import sys
import threading
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


class _FakeWindow:
    """Headless duck-typed replacement for pywebview Window."""

    def __init__(self, x: int = 120, y: int = 80, width: int = 1120, height: int = 700) -> None:
        self.x = x
        self.y = y
        self.width = width
        self.height = height
        self.frameless = False
        self.resizable = True
        self.on_top = False
        self.native = None
        self.js_calls: list[str] = []
        self.resize_calls: list[tuple[int, int]] = []
        self.move_calls: list[tuple[int, int]] = []
        self.shown_count = 0

    def evaluate_js(self, script: str) -> None:
        self.js_calls.append(script)

    def resize(self, width: int, height: int) -> None:
        self.width = width
        self.height = height
        self.resize_calls.append((width, height))

    def move(self, x: int, y: int) -> None:
        self.x = x
        self.y = y
        self.move_calls.append((x, y))

    def show(self) -> None:
        self.shown_count += 1


def test_window_mode_geometry_save_and_restore() -> None:
    from core.avatar import AvatarController
    from ui.app_window import DesktopAppWindow, MODE_OVERLAY, MODE_WINDOW

    avatar = AvatarController()
    app = DesktopAppWindow(avatar=avatar, initial_mode=MODE_WINDOW)
    fake_win = _FakeWindow(x=240, y=130, width=1260, height=780)
    app.window = fake_win
    app.api.set_window(fake_win)
    avatar.attach_window(fake_win)
    avatar.mark_ready()

    assert app.ui_mode == MODE_WINDOW

    # Enter Overlay Mode: saves (240, 130, 1260, 780) and shrinks to overlay footprint
    mode1 = app.set_ui_mode(MODE_OVERLAY)
    assert mode1 == MODE_OVERLAY
    assert app.ui_mode == MODE_OVERLAY
    assert app.api.ui_mode == MODE_OVERLAY
    assert fake_win.frameless is True
    assert fake_win.resizable is False
    assert fake_win.on_top is True
    assert fake_win.width == app.overlay_width
    assert fake_win.height == app.overlay_height
    assert any('window.setUiMode("overlay")' in s for s in fake_win.js_calls)

    # Simulate user dragging overlay window to another corner
    fake_win.x = 60
    fake_win.y = 90

    # Return to Windowed Mode: restores native frame and saved Windowed geometry
    mode2 = app.toggle_ui_mode()
    assert mode2 == MODE_WINDOW
    assert app.ui_mode == MODE_WINDOW
    assert fake_win.frameless is False
    assert fake_win.resizable is True
    assert fake_win.on_top == app.window_on_top
    assert (fake_win.x, fake_win.y, fake_win.width, fake_win.height) == (240, 130, 1260, 780)
    assert any('window.setUiMode("window")' in s for s in fake_win.js_calls)

    # Re-enter Overlay Mode via JsApi: remembers dragged overlay position
    res = app.api.toggle_ui_mode()
    assert res == {"mode": MODE_OVERLAY}
    assert (fake_win.x, fake_win.y) == (60, 90)


def test_synchronized_hotkey_and_tray_mode_triggers() -> None:
    from ui.hotkeys import ID_TOGGLE_MODE, MOD_CONTROL, MOD_NOREPEAT, MOD_SHIFT, HotkeyManager, parse_hotkey
    from ui.tray import SystemTray

    mods, vk = parse_hotkey("ctrl+shift+o")
    assert mods & MOD_CONTROL
    assert mods & MOD_SHIFT
    assert mods & MOD_NOREPEAT
    assert vk == ord("O")

    events: list[str] = []

    class _FakeAssistant:
        ui_mode = "window"
        is_muted = False

        def toggle_ui_mode(self) -> str:
            self.ui_mode = "overlay" if self.ui_mode == "window" else "window"
            events.append(f"mode:{self.ui_mode}")
            return self.ui_mode

    fake_app = _FakeAssistant()
    hm = HotkeyManager(on_toggle_mode=fake_app.toggle_ui_mode)
    assert hm.hotkey_toggle_mode.lower() == "ctrl+shift+o"

    hm._dispatch(ID_TOGGLE_MODE)
    assert fake_app.ui_mode == "overlay"
    assert events == ["mode:overlay"]

    tray = SystemTray(fake_app, title="Jian")
    assert tray._is_overlay_mode() is True
    tray._on_toggle_ui_mode()
    assert fake_app.ui_mode == "window"
    assert tray._is_overlay_mode() is False
    assert events == ["mode:overlay", "mode:window"]

    tray_src = (PROJECT_ROOT / "ui" / "tray.py").read_text(encoding="utf-8")
    assert "Switch to Overlay / Windowed Mode" in tray_src


def test_backend_settings_and_chat_queue() -> None:
    import main as main_mod
    from core.avatar import AvatarController
    from core.llm import CharacterBrain, SpeechSegment
    from core.voice import AnimeVoicePipeline

    brain = CharacterBrain()
    status_ollama = brain.set_llm_provider("ollama")
    assert brain.llm_provider == "ollama"
    assert status_ollama["provider"] == "ollama"
    assert status_ollama["active_label"] == "Local Ollama"

    status_hybrid = brain.set_llm_provider("hybrid")
    assert brain.llm_provider == "hybrid"
    assert status_hybrid["provider"] == "hybrid"

    app = main_mod.VTuberAssistant.__new__(main_mod.VTuberAssistant)
    app.text_only = False
    app.avatar = AvatarController()
    fake_win = _FakeWindow()
    app.avatar.attach_window(fake_win)
    app.avatar.mark_ready()
    app.window = type("W", (), {"ui_mode": "window", "api": None})()
    app.brain = brain
    app.voice = AnimeVoicePipeline()
    app.voice._loaded = True
    app.ear = None
    app.enable_vision = False
    app.tts_enabled = True
    app._piper_available = True
    app._warned_no_piper = True
    app._app_stop_event = threading.Event()
    app._listen_stop_event = threading.Event()
    app._muted_event = threading.Event()
    app.interrupt_event = threading.Event()
    app._speaking_flag = threading.Event()
    app._text_input_queue = queue.Queue()
    app._subtitle_tasks = set()
    app._subtitle_generation = 0
    app._loop = None
    app.subtitle_translator = "none"
    app.show_dual_subtitle = False
    app.character_name = "Jane"

    # Speech speed clamping [0.8, 1.2]
    s1 = app.set_speech_speed(1.5)
    assert s1["speech_speed"] == 1.2
    assert app.voice.gpt_sovits_speed == 1.2
    assert app.voice.voicevox_speed == 1.2

    s2 = app.set_speech_speed(0.5)
    assert s2["speech_speed"] == 0.8
    assert app.voice.gpt_sovits_speed == 0.8

    # Screen vision toggle syncs assistant + brain
    v1 = app.set_screen_vision(True)
    assert v1["screen_vision"] is True
    assert app.enable_vision is True
    assert app.brain.enable_vision is True

    # Subtitle-only mode skips synthesis cleanly
    tts_off = app.set_tts_mode("subtitle-only")
    assert tts_off["tts_enabled"] is False
    assert app._piper_available is False

    synth_called = {"count": 0}

    async def fail_if_synth(_jp: str):
        synth_called["count"] += 1
        raise AssertionError("synthesize should not be called in subtitle-only mode")

    app._synthesize_safe = fail_if_synth  # type: ignore[assignment]
    seg = SpeechSegment(emosi="sapa", teks="やあ、元気？ || Hai, apa kabar?")
    asyncio.run(app._speak_segment(seg, queue.Queue()))
    assert synth_called["count"] == 0
    assert any("addChatEntry" in s and "Hai, apa kabar?" in s for s in fake_win.js_calls)
    assert any("updateSubtitle" in s for s in fake_win.js_calls)

    # Re-enable TTS
    tts_on = app.set_tts_mode("gpt-sovits")
    assert tts_on["tts_enabled"] is True

    # Text chat queue works even when microphone is muted
    app._muted_event.set()
    app.ear = object()  # simulate voice mode with muted mic
    app.ptt_mode = False
    assert app.submit_chat_message("Hello Jane!") is True
    assert app._listen_stop_event.is_set()
    got = asyncio.run(app._get_user_input())
    assert got == "Hello Jane!"


def test_frontend_single_canvas_and_dual_mode_markup() -> None:
    html = (PROJECT_ROOT / "resources" / "web" / "index.html").read_text(encoding="utf-8")
    js = (PROJECT_ROOT / "resources" / "web" / "avatar.js").read_text(encoding="utf-8")

    # Single Live2D canvas requirement
    assert len(re.findall(r"<canvas\b", html)) == 1
    assert 'id="live2d-canvas"' in html

    # Mode classes & required layout rules
    assert "body.mode-window" in html
    assert "body.mode-overlay" in html
    assert "display: none !important" in html
    assert "background: transparent !important" in html
    assert 'id="settings-panel"' in html
    assert 'id="chat-panel"' in html
    assert 'id="overlay-hover-controls"' in html
    assert 'id="floating-subtitle-pill"' in html
    assert 'id="btn-to-overlay"' in html
    assert 'id="btn-to-window"' in html
    assert 'id="btn-overlay-mute"' in html
    assert 'id="chat-input"' in html
    assert 'id="slider-speed"' in html

    # Single WebGL init + ResizeObserver + transparent renderer + mode sync
    assert "ResizeObserver" in js
    assert "if (!state.live2dApp)" in js
    assert "backgroundAlpha: 0" in js
    assert "transparent: true" in js
    assert "window.setUiMode" in js
    assert "pywebview-drag-region" in js
    assert "window.addChatEntry" in js
    assert "window.syncSettings" in js


if __name__ == "__main__":
    test_window_mode_geometry_save_and_restore()
    test_synchronized_hotkey_and_tray_mode_triggers()
    test_backend_settings_and_chat_queue()
    test_frontend_single_canvas_and_dual_mode_markup()
    print("[PASS] All dual-mode UI tests passed.")
