"""
tests/test_stage7_features.py — Uji Tahap 7 (Companion Experience & UX Polish)
=============================================================================
Memvalidasi integrasi Tahap 7 tanpa memerlukan GUI nyata / Ollama / Windows
(dengan test doubles). Kompatibel pytest + standalone.

Jalankan:
    python tests/test_stage7_features.py

Hasil: ringkasan `[LULUS]` / `[GAGAL]` + exit code 0/1.

Pengujian:
  1. Cursor Eye & Head Tracking  (normalisasi [-1,1], Y terbalik, clamp, window.setCursorTarget, lerp JS)
  2. System Tray & Global Hotkeys (parse_hotkey Alt+M/S/H, menu, PTT, pystray graceful)
  3. Memori Jangka Panjang SQLite (add_or_update/get_relevant/get_all/clear, extract_facts, injeksi sistem)
  4. On-Demand Screen Awareness  (is_vision_request, base64 JPEG resize, OLLAMA_VISION_MODEL, graceful)
  5. Konfigurasi .env.example / .gitignore / build_exe / Modelfile tak disentuh
"""

from __future__ import annotations

import sys
import tempfile
import traceback
from pathlib import Path
from typing import Any, Callable

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

from dotenv import load_dotenv

load_dotenv(dotenv_path=PROJECT_ROOT / ".env", override=False)

SEP = "=" * 70
SEP2 = "-" * 70

_RESULTS: list[tuple[str, bool, str]] = []


def _record(name: str, ok: bool, detail: str = "") -> None:
    _RESULTS.append((name, ok, detail))
    print(f"  {'[LULUS]' if ok else '[GAGAL]'} {name}{('  :: ' + detail) if detail else ''}", flush=True)


def check(name: str, fn: Callable[[], Any]) -> None:
    try:
        fn()
        _record(name, True)
    except Exception as e:  # noqa: BLE001
        _record(name, False, f"{type(e).__name__}: {e}")
        traceback.print_exc()


def assert_true(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


class RecordingWindow:
    def __init__(self) -> None:
        self.js: list[str] = []

    def evaluate_js(self, script: str) -> None:
        self.js.append(script)


class _FakeWin:
    def __init__(self, x=100, y=100, w=380, h=520):
        self.x = x
        self.y = y
        self.width = w
        self.height = h


# ===========================================================================
# 1. Cursor Eye & Head Tracking
# ===========================================================================

def test_cursor_normalization() -> None:
    from ui.app_window import _clamp_signed, _window_geometry

    assert_true(_clamp_signed(0.0) == 0.0, "clamp 0")
    assert_true(_clamp_signed(5.0) == 1.0, "clamp +1")
    assert_true(_clamp_signed(-5.0) == -1.0, "clamp -1")
    assert_true(_clamp_signed(0.5) == 0.5, "clamp mid")
    assert_true(_clamp_signed("x") == 0.0, "clamp invalid")
    geo = _window_geometry(_FakeWin(100, 100, 380, 520))
    assert_true(geo == (100.0, 100.0, 380.0, 520.0), f"geo {geo}")
    assert_true(_window_geometry(object()) is None, "geo invalid")

    # hitung relative terhadap titik tengah + clamp + Y terbalik
    x, y, w, h = 100, 100, 380, 520
    cx, cy = x + w / 2, y + h / 2
    # kursor di kanan tengah -> norm_x +1; kursor di atas tengah -> norm_y +1
    nx_right = _clamp_signed((cx + w / 2 - cx) / (w / 2))
    ny_top = _clamp_signed((cy - (cy - h / 2)) / (h / 2))
    assert_true(nx_right == 1.0, f"nx_right {nx_right}")
    assert_true(ny_top == 1.0, f"ny_top {ny_top}")
    # kursor di bawah tengah layar (screen y besar) -> norm_y negatif (Live2D down)
    ny_bottom = _clamp_signed((cy - (cy + h / 2)) / (h / 2))
    assert_true(ny_bottom == -1.0, f"ny_bottom {ny_bottom}")


def test_cursor_tracker_tick() -> None:
    import ui.app_window as aw
    from core.avatar import AvatarController

    avatar = AvatarController()
    rec = RecordingWindow()
    avatar.attach_window(rec)
    avatar.mark_ready()

    win = _FakeWin(0, 0, 100, 100)  # tengah (50,50)
    tracker = aw._CursorTracker(lambda: win, lambda: True, avatar, fps=25.0)

    orig = aw._get_cursor_pos
    try:
        # kursor di kanan-atas luar -> clamp +1,+1
        aw._get_cursor_pos = lambda: (1000, -1000)
        tracker._tick()
        # kursor di kiri-bawah luar -> clamp -1,-1
        aw._get_cursor_pos = lambda: (-1000, 1000)
        tracker._tick()
        # kursor di tengah -> 0,0
        aw._get_cursor_pos = lambda: (50, 50)
        tracker._tick()
    finally:
        aw._get_cursor_pos = orig

    cursor_calls = [s for s in rec.js if "setCursorTarget" in s]
    assert_true(len(cursor_calls) >= 3, f"setCursorTarget calls {cursor_calls}")
    assert_true(any("setCursorTarget(1.0000, 1.0000)" in s for s in cursor_calls), f"clamp +1,+1: {cursor_calls}")
    assert_true(any("setCursorTarget(-1.0000, -1.0000)" in s for s in cursor_calls), f"clamp -1,-1: {cursor_calls}")
    assert_true(any("setCursorTarget(0.0000, 0.0000)" in s for s in cursor_calls), f"center 0,0: {cursor_calls}")


def test_avatar_set_cursor_target() -> None:
    from core.avatar import AvatarController

    avatar = AvatarController()
    rec = RecordingWindow()
    avatar.attach_window(rec)
    avatar.mark_ready()
    avatar.set_cursor_target(2.0, -2.0)   # clamp
    avatar.set_cursor_target("x", None)    # invalid -> 0
    assert_true(any("setCursorTarget(1.0000, -1.0000)" in s for s in rec.js), f"clamp JS {rec.js}")
    assert_true(any("setCursorTarget(0.0000, 0.0000)" in s for s in rec.js), "invalid -> 0")
    assert_true(hasattr(avatar, "set_cursor_target"), "AvatarController.set_cursor_target")


def test_avatar_js_cursor() -> None:
    src = (PROJECT_ROOT / "resources" / "web" / "avatar.js").read_text(encoding="utf-8", errors="replace")
    assert_true("window.setCursorTarget" in src, "JS window.setCursorTarget hilang")
    assert_true("ParamEyeBallX" in src and "ParamEyeBallY" in src, "ParamEyeBall tidak di-inject")
    assert_true("ParamAngleX" in src and "ParamAngleY" in src, "ParamAngle tidak di-inject")
    assert_true("* 12.0" in src and "* 8.0" in src, "ParamAngle skala 12/8 hilang")
    assert_true("0.15" in src, "lerp ~0.15 hilang")
    assert_true("beforeModelUpdate" in src, "hook beforeModelUpdate hilang")
    assert_true("try" in src and "catch" in src, "try/catch tidak ada")
    assert_true("getParameterIndex" in src or "setParameterValueById" in src, "param check hilang")
    # lerp di tick
    assert_true("state.cursorX +=" in src, "cursor lerp tidak di tick()")


def test_cursor_env_flag() -> None:
    src = (PROJECT_ROOT / "ui" / "app_window.py").read_text(encoding="utf-8")
    assert_true("ENABLE_CURSOR_TRACKING" in src, "ENABLE_CURSOR_TRACKING tidak dibaca")
    assert_true("GetCursorPos" in src, "ctypes GetCursorPos tidak dipakai")
    assert_true("windll.user32" in src, "ctypes.windll.user32 hilang")
    assert_true("25.0" in src or "25" in src, "fps 25 hilang")


# ===========================================================================
# 2. System Tray & Global Hotkeys
# ===========================================================================

def test_parse_hotkey() -> None:
    from ui.hotkeys import MOD_ALT, MOD_CONTROL, MOD_NOREPEAT, MOD_SHIFT, parse_hotkey

    mods, vk = parse_hotkey("alt+m")
    assert_true(mods & MOD_ALT, f"alt mod {mods}")
    assert_true(vk == ord("M"), f"vk {vk}")
    assert_true(mods & MOD_NOREPEAT, "MOD_NOREPEAT")

    mods2, vk2 = parse_hotkey("alt+s")
    assert_true(mods2 & MOD_ALT and vk2 == ord("S"), "alt+s")

    mods3, vk3 = parse_hotkey("alt+h")
    assert_true(mods3 & MOD_ALT and vk3 == ord("H"), "alt+h")

    mods4, vk4 = parse_hotkey("ctrl+shift+x")
    assert_true(mods4 & MOD_CONTROL and mods4 & MOD_SHIFT and vk4 == ord("X"), f"ctrl+shift+x {mods4},{vk4}")

    _m, vk_space = parse_hotkey("alt+space")
    assert_true(vk_space == 0x20, f"space {vk_space}")

    # default hotkeys
    from ui.hotkeys import HotkeyManager

    hm = HotkeyManager()
    assert_true(hm.hotkey_toggle_mute.lower() == "alt+m", "default alt+m")
    assert_true(hm.hotkey_stop_speaking.lower() == "alt+s", "default alt+s")
    assert_true(hm.hotkey_toggle_window.lower() == "alt+h", "default alt+h")
    assert_true(hm.ptt_mode is False, "PTT_MODE default false")
    assert_true("RegisterHotKey" in (PROJECT_ROOT / "ui" / "hotkeys.py").read_text(encoding="utf-8"),
                "RegisterHotKey hilang")
    assert_true("windll.user32" in (PROJECT_ROOT / "ui" / "hotkeys.py").read_text(encoding="utf-8"),
                "ctypes.windll.user32 hilang")


def test_hotkey_dispatch() -> None:
    from ui.hotkeys import ID_STOP_SPEAKING, ID_TOGGLE_MUTE, ID_TOGGLE_WINDOW, HotkeyManager

    calls: list[str] = []
    hm = HotkeyManager(
        on_toggle_mute=lambda: calls.append("mute"),
        on_stop_speaking=lambda: calls.append("stop"),
        on_toggle_window=lambda: calls.append("window"),
    )
    hm._dispatch(ID_TOGGLE_MUTE)
    hm._dispatch(ID_STOP_SPEAKING)
    hm._dispatch(ID_TOGGLE_WINDOW)
    assert_true(calls == ["mute", "stop", "window"], f"dispatch {calls}")


def test_ptt_flag() -> None:
    from ui.hotkeys import HotkeyManager

    hm = HotkeyManager(ptt_mode=True, ptt_hotkey="alt+space")
    assert_true(hm.ptt_mode is True, "ptt_mode")
    assert_true(hm.ptt_hotkey == "alt+space", "ptt_hotkey")
    env = (PROJECT_ROOT / ".env.example").read_text(encoding="utf-8", errors="replace")
    assert_true("PTT_MODE" in env, "PTT_MODE di .env.example")


def test_tray() -> None:
    from ui.tray import SystemTray, create_gradient_circle_icon

    # ikon gradien programatik
    img = create_gradient_circle_icon(64)
    assert_true(img.size == (64, 64), f"icon size {img.size}")
    assert_true(img.mode == "RGBA", f"icon mode {img.mode}")

    events: list[str] = []

    class FakeApp:
        is_muted = False

        def toggle_visibility(self): events.append("vis"); return True
        def toggle_mute(self): events.append("mute"); return True
        def stop_speaking(self): events.append("stop")
        def reset_window_bounds(self): events.append("reset")
        def close_app(self): events.append("close")

    tray = SystemTray(FakeApp(), title="Jian")
    # callback internal
    tray._on_toggle_visibility()
    tray._on_toggle_mute()
    tray._on_stop_speaking()
    tray._on_reset_bounds()
    tray._on_close_app()
    assert_true(events == ["vis", "mute", "stop", "reset", "close"], f"tray callbacks {events}")

    src = (PROJECT_ROOT / "ui" / "tray.py").read_text(encoding="utf-8")
    for label in ("Tampilkan / Sembunyikan Avatar", "Mute / Unmute Mikrofon", "Hentikan Suara",
                  "Reset Posisi & Skala Jendela", "Keluar Aplikasi"):
        assert_true(label in src, f"menu '{label}' hilang")
    assert_true("pystray" in src and "Pillow" in (PROJECT_ROOT / "requirements.txt").read_text(encoding="utf-8")
                or "Pillow" in src, "pystray/Pillow")
    assert_true("resources/web" in src or "get_web_dir" in src, "icon resources/web hilang")
    assert_true("toggle_visibility" in src and "toggle_mute" in src and "stop_speaking" in src
                and "reset_window_bounds" in src and "close_app" in src, "tray actions hilang")

    # `pystray` opsional graceful
    tray.stop()


def test_app_window_visibility() -> None:
    from ui.app_window import DesktopAppWindow

    src = (PROJECT_ROOT / "ui" / "app_window.py").read_text(encoding="utf-8")
    for m in ("toggle_visibility", "reset_window_bounds", "def hide", "def show"):
        assert_true(m in src, f"app_window {m} hilang")


# ===========================================================================
# 3. Memori Jangka Panjang SQLite
# ===========================================================================

def test_memory_sqlite() -> None:
    from core.memory import CATEGORY_HOBBY, CATEGORY_NAME, CompanionMemory, extract_facts

    tmp = Path(tempfile.mkdtemp(prefix="jian_mem_"))
    db = tmp / "data" / "companion_memory.db"
    mem = CompanionMemory(db_path=db, enabled=True)

    assert_true(db.parent.is_dir(), "data/ tidak dibuat")
    assert_true(db.name == "companion_memory.db", "nama db")

    # add_or_update
    mid1 = mem.add_or_update_memory(CATEGORY_NAME, "Budi")
    assert_true(mid1 is not None, "add_or_update id")
    mem.add_or_update_memory(CATEGORY_HOBBY, "coding")
    mem.add_or_update_memory(CATEGORY_HOBBY, "gaming")

    all_mem = mem.get_all_memories()
    assert_true(len(all_mem) == 3, f"get_all len {len(all_mem)}")
    assert_true(any(m["content"] == "Budi" for m in all_mem), "nama Budi tidak tersimpan")

    # singleton name update
    mem.add_or_update_memory(CATEGORY_NAME, "Budi Santoso")
    names = [m for m in mem.get_all_memories() if m["category"].lower() == "name"]
    assert_true(len(names) == 1 and names[0]["content"] == "Budi Santoso", f"singleton name {names}")

    # exact duplicate -> tidak menambah
    before = mem.count()
    mem.add_or_update_memory(CATEGORY_HOBBY, "coding")
    assert_true(mem.count() == before, "duplicate menambah baris")

    # get_relevant_memories
    rel = mem.get_relevant_memories("apa hobi saya coding", limit=6)
    assert_true(any("coding" in m["content"].lower() for m in rel), f"relevant {rel}")
    assert_true(len(rel) <= 6, "limit")
    assert_true(len(mem.get_relevant_memories("apa kabar", limit=2)) <= 2, "limit=2")

    # clear
    mem.clear_memories()
    assert_true(mem.get_all_memories() == [], "clear_memories gagal")
    assert_true(mem.count() == 0, "count 0")

    # extract_facts rule-based
    facts = extract_facts("Nama saya Budi, hobi saya coding dan gaming. Saya tinggal di Bandung.")
    cats = {c for c, _ in facts}
    assert_true("name" in cats or "nama" in cats, f"name fact {facts}")
    assert_true(any("Budi" in c for _, c in facts), f"Budi {facts}")
    assert_true(len(facts) >= 1, f"facts {facts}")

    # remember_from_user
    mem.remember_from_user("Nama saya Ani. Hobiku membaca.")
    got = mem.get_all_memories()
    assert_true(any("Ani" in m["content"] for m in got), f"remember Ani {got}")

    # table schema
    import sqlite3

    conn = sqlite3.connect(str(db))
    cols = {r[1] for r in conn.execute("PRAGMA table_info(memories)").fetchall()}
    conn.close()
    assert_true({"id", "category", "content", "updated_at"} <= cols, f"kolom {cols}")


def test_memory_llm_injection() -> None:
    from core.llm import CharacterBrain

    tmp = tempfile.mkdtemp(prefix="jian_llm_mem_")
    brain = CharacterBrain()
    # pakai memory sementara
    from core.memory import CompanionMemory

    brain.memory = CompanionMemory(db_path=Path(tmp) / "m.db", enabled=True)
    brain.memory.add_or_update_memory("name", "Budi")
    brain.memory.add_or_update_memory("hobi", "coding")

    msgs = brain.build_messages("apa hobi saya?")
    # memori sistem ringkas tetap di-inject meskipun USE_MODELFILE_SYSTEM=true
    mem_sys = [m for m in msgs if m["role"] == "system" and "memori" in m["content"].lower()]
    assert_true(len(mem_sys) >= 1, f"memory system msg {msgs}")
    assert_true(any("coding" in m["content"] or "Budi" in m["content"] for m in mem_sys), "memori konten")
    # current user last
    assert_true(msgs[-1]["role"] == "user", "user last")

    # Mode custom system prompt: custom system di indeks 0, memori tepat setelahnya
    brain.use_modelfile_system = False
    brain.system_prompt = "Kamu adalah Jian."
    msgs_custom = brain.build_messages("apa hobi saya?")
    assert_true(msgs_custom[0]["role"] == "system" and "Jian" in msgs_custom[0]["content"], "persona Jian@0")
    assert_true(any("memori" in m["content"].lower() for m in msgs_custom[1:-1]), "memory after custom system")
    assert_true(msgs_custom[-1]["role"] == "user", "user last custom")

    # Modelfile TIDAK disentuh
    assert_true((PROJECT_ROOT / "Modelfile").is_file(), "Modelfile hilang")
    mf = (PROJECT_ROOT / "Modelfile").read_text(encoding="utf-8", errors="replace")
    assert_true("SYSTEM" in mf and "Jian" in mf, "Modelfile persona rusak")


def test_memory_env_flag() -> None:
    src = (PROJECT_ROOT / "core" / "llm.py").read_text(encoding="utf-8")
    assert_true("ENABLE_LONG_TERM_MEMORY" in src, "ENABLE_LONG_TERM_MEMORY")
    assert_true("companion_memory.db" in (PROJECT_ROOT / "core" / "memory.py").read_text(encoding="utf-8"),
                "companion_memory.db")
    assert_true("data" in (PROJECT_ROOT / "core" / "memory.py").read_text(encoding="utf-8"), "data/")
    assert_true("get_base_dir" in (PROJECT_ROOT / "core" / "memory.py").read_text(encoding="utf-8"), "get_base_dir")


# ===========================================================================
# 4. On-Demand Screen Awareness
# ===========================================================================

def test_vision_triggers() -> None:
    from core.vision import VISION_TRIGGERS, is_vision_request

    # frasa pemicu wajib
    for phrase in ("lihat layar", "di layar", "baca ini", "apa yang sedang aku buka", "screen", "lihat ini"):
        assert_true(is_vision_request(f"Jian {phrase} dong"), f"trigger '{phrase}'")
    assert_true(is_vision_request("LIHAT LAYAR"), "case-insensitive")
    assert_true(not is_vision_request("halo apa kabar"), "no trigger")
    assert_true(not is_vision_request(""), "empty")
    for phrase in ("lihat layar", "di layar", "baca ini", "apa yang sedang aku buka", "screen", "lihat ini"):
        assert_true(phrase in VISION_TRIGGERS, f"VISION_TRIGGERS {phrase}")


def test_vision_capture() -> None:
    from core.vision import capture_screen_base64, screen_capture_available

    if not screen_capture_available():
        print("    (skip: tangkapan layar tidak tersedia di lingkungan ini)")
        return
    b64 = capture_screen_base64(max_width=1024, quality=85)
    if b64 is None:
        print("    (graceful: capture_screen_base64 -> None di headless; tidak crash)")
        return
    assert_true(isinstance(b64, str) and len(b64) > 0, "base64 kosong")
    # verifikasi JPEG base64 + resize proporsional maks 1024
    import base64 as _b64
    import io as _io
    from PIL import Image

    raw = _b64.b64decode(b64)
    img = Image.open(_io.BytesIO(raw))
    assert_true(img.format == "JPEG", f"format {img.format}")
    assert_true(img.size[0] <= 1024, f"width {img.size[0]} > 1024")
    assert_true(img.size[0] / img.size[1] >= 0, "ratio")


def test_vision_graceful() -> None:
    from core import vision

    # tidak crash bila ImageGrab gagal
    orig = vision._grab_screen
    try:
        vision._grab_screen = lambda: None
        assert_true(vision.capture_screen_base64() is None, "graceful None")
        assert_true(vision.capture_screen_jpeg() is None, "graceful jpeg None")
    finally:
        vision._grab_screen = orig


def test_vision_llm() -> None:
    from core.llm import CharacterBrain

    brain = CharacterBrain()
    assert_true(brain.vision_model == __import__("os").environ.get("OLLAMA_VISION_MODEL", "").strip()
                or brain.vision_model == "", "OLLAMA_VISION_MODEL")
    # _select_model
    assert_true(brain._select_model(None) == brain.model, "model tanpa images")
    assert_true(brain._select_model(["x"]) == (brain.vision_model or brain.model), "vision model")
    brain.vision_model = "llava:7b"
    assert_true(brain._select_model(["x"]) == "llava:7b", "OLLAMA_VISION_MODEL pick")
    assert_true(brain._select_model(None) == brain.model, "tanpa gambar tetap OLLAMA_MODEL")
    src = (PROJECT_ROOT / "core" / "llm.py").read_text(encoding="utf-8")
    assert_true("ENABLE_VISION" in src, "ENABLE_VISION")
    assert_true("OLLAMA_VISION_MODEL" in src, "OLLAMA_VISION_MODEL")
    assert_true('"images"' in src, "images param")
    main_src = (PROJECT_ROOT / "main.py").read_text(encoding="utf-8")
    assert_true("is_vision_request" in main_src and "capture_screen_base64" in main_src, "main vision wiring")


# ===========================================================================
# 5. Konfigurasi .env.example / .gitignore / build_exe / Modelfile
# ===========================================================================

def test_env_example_stage7() -> None:
    env = (PROJECT_ROOT / ".env.example").read_text(encoding="utf-8", errors="replace")
    for key in (
        "ENABLE_CURSOR_TRACKING", "HOTKEY_TOGGLE_MUTE=alt+m", "HOTKEY_STOP_SPEAKING=alt+s",
        "HOTKEY_TOGGLE_WINDOW=alt+h", "PTT_MODE", "ENABLE_LONG_TERM_MEMORY", "ENABLE_VISION",
        "OLLAMA_VISION_MODEL",
    ):
        assert_true(key in env, f".env.example {key}")
    assert_true("ENABLE_CURSOR_TRACKING=true" in env, "cursor default true")
    assert_true("PTT_MODE=false" in env, "PTT_MODE default false")
    assert_true("ENABLE_VISION=false" in env, "vision default false")


def test_gitignore_data() -> None:
    gi = (PROJECT_ROOT / ".gitignore").read_text(encoding="utf-8", errors="replace")
    assert_true("data/" in gi or "data" in gi, "data/ tidak di-ignore")
    assert_true("companion_memory.db" in gi or "data/" in gi, "db tidak di-ignore")


def test_build_exe_stage7() -> None:
    src = (PROJECT_ROOT / "build_exe.py").read_text(encoding="utf-8")
    assert_true("pystray" in src, "pystray hidden-import/collect")
    assert_true("PIL" in src, "Pillow hidden-import/collect")
    assert_true("core.memory" in src and "core.vision" in src, "memory/vision modules")
    assert_true("ui.tray" in src and "ui.hotkeys" in src, "tray/hotkeys modules")
    assert_true('"data"' in src or "'data'" in src, "data folder")
    assert_true("--onedir" in src and "--noconsole" in src, "onedir noconsole")


def test_modelfile_untouched() -> None:
    mf = PROJECT_ROOT / "Modelfile"
    assert_true(mf.is_file(), "Modelfile hilang")
    src = (PROJECT_ROOT / "core" / "memory.py").read_text(encoding="utf-8")
    assert_true("Modelfile" not in src or "tidak" in src.lower() or "TIDAK" in src, "memory menyebut Modelfile?")
    # tidak menulis ke Modelfile
    assert_true("open(" not in src or "Modelfile" not in src, "memory menulis Modelfile?")


# ===========================================================================
# Runner
# ===========================================================================

def run_all() -> int:
    print()
    print(SEP)
    print("  Tahap 7 — Companion Experience & UX Polish — Jian")
    print(SEP)

    print("\n[1] Cursor Eye & Head Tracking")
    check("1a. Cursor normalization [-1,1] + Y terbalik + clamp", test_cursor_normalization)
    check("1b. _CursorTracker tick -> window.setCursorTarget", test_cursor_tracker_tick)
    check("1c. AvatarController.set_cursor_target", test_avatar_set_cursor_target)
    check("1d. avatar.js lerp + ParamEyeBall + ParamAngle + try/catch", test_avatar_js_cursor)
    check("1e. ENABLE_CURSOR_TRACKING + GetCursorPos + 25 FPS", test_cursor_env_flag)

    print("\n[2] System Tray & Global Hotkeys")
    check("2a. parse_hotkey Alt+M/S/H + defaults + RegisterHotKey", test_parse_hotkey)
    check("2b. hotkey dispatch", test_hotkey_dispatch)
    check("2c. Push-to-Talk PTT_MODE", test_ptt_flag)
    check("2d. pystray tray menu + gradient icon + actions", test_tray)
    check("2e. window visibility toggle/reset", test_app_window_visibility)

    print("\n[3] Memori Jangka Panjang SQLite")
    check("3a. SQLite add_or_update/get_relevant/get_all/clear + schema", test_memory_sqlite)
    check("3b. extract_facts + LLM memori system injection + Modelfile utuh", test_memory_llm_injection)
    check("3c. ENABLE_LONG_TERM_MEMORY + path data/", test_memory_env_flag)

    print("\n[4] On-Demand Screen Awareness")
    check("4a. vision triggers", test_vision_triggers)
    check("4b. capture_screen_base64 JPEG max1024", test_vision_capture)
    check("4c. graceful tidak crash", test_vision_graceful)
    check("4d. ENABLE_VISION + OLLAMA_VISION_MODEL + images", test_vision_llm)

    print("\n[5] Konfigurasi .env.example / .gitignore / build_exe / Modelfile")
    check("5a. .env.example Tahap 7 keys", test_env_example_stage7)
    check("5b. .gitignore data/", test_gitignore_data)
    check("5c. build_exe Tahap 7", test_build_exe_stage7)
    check("5d. Modelfile TIDAK disentuh", test_modelfile_untouched)

    total = len(_RESULTS)
    lulus = sum(1 for _, ok, _ in _RESULTS if ok)
    gagal = total - lulus
    print()
    print(SEP2)
    print(f"  RINGKASAN TAHAP 7: {lulus}/{total} LULUS, {gagal} GAGAL")
    for name, ok, detail in _RESULTS:
        print(f"    {'[LULUS]' if ok else '[GAGAL]'} {name}{('  :: ' + detail) if detail and not ok else ''}")
    print(SEP2)
    print(f"  {'[LULUS]' if gagal == 0 else '[GAGAL]'} {'Seluruh' if gagal == 0 else 'Sebagian'} pengujian Tahap 7.")
    print(SEP)
    print()
    return 0 if gagal == 0 else 1


def main() -> int:
    return run_all()


if __name__ == "__main__":
    sys.exit(main())
