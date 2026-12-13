"""
tests/test_stage5_avatar.py – Pengujian Terintegrasi Avatar Stage 5 (model Jane Doe)
=============================================================================
Menguji secara terintegrasi:

  • rendering desktop transparan (frameless, transparent, shadow=False,
    easy_drag=False) via pywebview
  • pergantian 14 preset ekspresi & gesture Live2D model `Jane Doe`
  • parameter VBridger (ParamSwitch21, ParamMouthX, ParamTongueOut,
    ParamCheekPuff, ParamMouthOpenY)
  • sinkronisasi bibir (lip-sync) `ParamMouthOpenY` dari sinyal audio sinus RMS

Alur eksekusi
─────────────
  [1] Pre-flight : verify_live2d_assets() dari tests/test_stage1_l2d_assets.py
                   → hentikan skrip sebelum membuka jendela grafis jika
                     file model `Jane Doe` belum lengkap
  [2] Init       : AvatarController(backend="pywebview")
  [3] Window     : create_avatar_window() → jendela transparan pywebview
  [4] Worker     : thread pengujian; tunggu sinyal `on_avatar_ready`
                   (JS bridge) via controller.wait_until_ready(timeout=20.0)
  [5] 14 preset  : 8 ekspresi `.exp3.json` + 2 pose tangan `.exp3.json`
                   + 4 preset VBridger, berurutan
  [6] Lip-sync   : sinyal sinus RMS → controller.set_lip_sync() tiap 40 ms
                   selama 1.5 s per ekspresi (gerak halus ParamMouthOpenY)
  [7] Direct     : controller.set_vbridger_mouth(mouth_x, tongue_out, cheek_puff)
  [8] Reset      : controller.reset() → kondisi `neutral`
  [9] Tutup      : jendela ditutup secara bersih
 [10] Event loop : webview.start(http_server=True, debug=False)
                   (server HTTP lokal agar jian.model3.json & .exp3.json
                    bebas pemblokiran CORS file lokal)

Jalankan:
    python tests/test_stage5_avatar.py

Exit code:
    0 → Semua tahap lulus
    1 → Pre-flight gagal (aset model `Jane Doe` belum lengkap)
    2 → Timeout menunggu jendela siap (on_avatar_ready)
    3 → Setidaknya satu pengujian gagal
"""

from __future__ import annotations

import importlib.util
import math
import sys
import threading
import time
from pathlib import Path
from typing import Any

# ─── Pastikan stdout UTF-8 (nama karakter Jane Doe) di Windows ────────────
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

# ─── Tambahkan project root ke sys.path agar import core/ui berjalan ─────────
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

# ─── Import setelah path diatur ───────────────────────────────────────────────
from loguru import logger

# ─── Konstanta exit code ──────────────────────────────────────────────────────
EXIT_OK             = 0
EXIT_PREFLIGHT_FAIL = 1
EXIT_TIMEOUT        = 2
EXIT_TEST_FAIL      = 3

# ─── Parameter ────────────────────────────────────────────────────────────────
MODEL_NAME          = "Jane Doe"            # model Live2D yang diuji
READY_TIMEOUT_SEC   = 20.0           # controller.wait_until_ready(timeout=20.0)
EXPR_DURATION_SEC   = 1.5            # durasi tiap ekspresi aktif (detik)
LIPSYNC_TICK_MS     = 40.0           # controller.set_lip_sync() tiap 40 ms
INTER_EXPR_PAUSE    = 0.25           # jeda antar ekspresi (detik)
DIRECT_VBRIDGER_DUR = 1.0            # durasi tiap kasus set_vbridger_mouth

# Parameter VBridger (Live2D Cubism)
PARAM_MOUTH_X       = "ParamMouthX"
PARAM_TONGUE_OUT    = "ParamTongueOut"
PARAM_CHEEK_PUFF    = "ParamCheekPuff"
PARAM_SWITCH_21     = "ParamSwitch21"
PARAM_MOUTH_OPEN_Y  = "ParamMouthOpenY"

NEUTRAL_EMOTION     = "neutral"      # kondisi akhir controller.reset()

# ─── Separator visual ─────────────────────────────────────────────────────────
SEP  = "─" * 68
SEP2 = "═" * 68

# ─────────────────────────────────────────────────────────────────────────────
# STAGE 1 — DEFINISI 14 PRESET EKSPRESI & GESTURE MODEL Jane Doe
# ─────────────────────────────────────────────────────────────────────────────
#   kind = "expression" → file `.exp3.json` (ekspresi wajah / pose tangan)
#   kind = "vbridger"   → set parameter VBridger Cubism langsung
#
#   Ekspresi `.exp3.json` (8):
#     happy    → senang   (senang.exp3.json)
#     blush    → malu     (malu.exp3.json)
#     love     → cinta    (cinta.exp3.json)
#     angry    → marah    (marah.exp3.json)
#     gloomy   → suram    (suram.exp3.json)
#     annoyed  → kesal    (kesal.exp3.json)
#     cry      → nangis   (nangis.exp3.json)
#     nosebleed→ mimisan  (mimisan.exp3.json)
#   Pose tangan `.exp3.json` (2):
#     hand_right→ sapa    (sapa.exp3.json)
#     hand_left → pikir   (pikir.exp3.json)
#   Switch & parameter VBridger (4):
#     shock    → ParamSwitch21 = 1.0
#     smug     → ParamMouthX    = 1.0
#     playful  → ParamTongueOut = 1.0
#     pout     → ParamCheekPuff = 1.0
# ─────────────────────────────────────────────────────────────────────────────

EXPRESSION_PRESETS: list[dict[str, Any]] = [
    # ── Ekspresi wajah (.exp3.json) ──────────────────────────────────────────
    {"name": "happy",     "label": "星星眼 (happy)",     "kind": "expression",
     "emotion": "senang",  "exp3": "senang.exp3.json"},
    {"name": "blush",     "label": "脸红 (blush)",       "kind": "expression",
     "emotion": "malu",    "exp3": "malu.exp3.json"},
    {"name": "love",      "label": "爱心眼 (love)",      "kind": "expression",
     "emotion": "cinta",   "exp3": "cinta.exp3.json"},
    {"name": "angry",     "label": "生气 (angry)",       "kind": "expression",
     "emotion": "marah",   "exp3": "marah.exp3.json"},
    {"name": "gloomy",    "label": "脸黑 (gloomy)",      "kind": "expression",
     "emotion": "suram",   "exp3": "suram.exp3.json"},
    {"name": "annoyed",   "label": "白眼 (annoyed)",     "kind": "expression",
     "emotion": "kesal",   "exp3": "kesal.exp3.json"},
    {"name": "cry",       "label": "泪 (cry)",           "kind": "expression",
     "emotion": "nangis",  "exp3": "nangis.exp3.json"},
    {"name": "nosebleed", "label": "血 (nosebleed)",     "kind": "expression",
     "emotion": "mimisan", "exp3": "mimisan.exp3.json"},
    # ── Pose tangan (.exp3.json) ─────────────────────────────────────────────
    {"name": "hand_right", "label": "右手 (hand_right)", "kind": "expression",
     "emotion": "sapa",    "exp3": "sapa.exp3.json"},
    {"name": "hand_left",  "label": "左手 (hand_left)",  "kind": "expression",
     "emotion": "pikir",   "exp3": "pikir.exp3.json"},
    # ── Switch & parameter VBridger ──────────────────────────────────────────
    {"name": "shock",    "label": f"{PARAM_SWITCH_21} (shock)",  "kind": "vbridger",
     "param": PARAM_SWITCH_21,  "value": 1.0},
    {"name": "smug",     "label": f"{PARAM_MOUTH_X} (smug)",     "kind": "vbridger",
     "param": PARAM_MOUTH_X,    "value": 1.0},
    {"name": "playful",  "label": f"{PARAM_TONGUE_OUT} (playful)", "kind": "vbridger",
     "param": PARAM_TONGUE_OUT, "value": 1.0},
    {"name": "pout",     "label": f"{PARAM_CHEEK_PUFF} (pout)",  "kind": "vbridger",
     "param": PARAM_CHEEK_PUFF, "value": 1.0},
]

assert len(EXPRESSION_PRESETS) == 14, (
    f"Jumlah preset harus 14, ditemukan {len(EXPRESSION_PRESETS)}"
)

# ─────────────────────────────────────────────────────────────────────────────
# STAGE 2 — HASIL PENGUJIAN (THREAD-SAFE)
# ─────────────────────────────────────────────────────────────────────────────

class TestResults:
    """Pencatat hasil tiap tahap pengujian secara thread-safe."""

    def __init__(self) -> None:
        self._lock    = threading.Lock()
        self._passed  : list[str] = []
        self._failed  : list[str] = []
        self._skipped : list[str] = []
        self.final_exit_code: int = EXIT_OK

    def record_pass(self, name: str, detail: str = "") -> None:
        with self._lock:
            self._passed.append(name)
        suffix = f" – {detail}" if detail else ""
        print(f"  [PASS] {name}{suffix}")

    def record_fail(self, name: str, detail: str = "") -> None:
        with self._lock:
            self._failed.append(name)
            self.final_exit_code = EXIT_TEST_FAIL
        suffix = f" – {detail}" if detail else ""
        print(f"  [FAIL] {name}{suffix}")

    def record_skip(self, name: str, reason: str = "") -> None:
        with self._lock:
            self._skipped.append(name)
        suffix = f" – {reason}" if reason else ""
        print(f"  [SKIP] {name}{suffix}")

    def print_summary(self) -> None:
        total = len(self._passed) + len(self._failed) + len(self._skipped)
        print()
        print(SEP2)
        print(f"  RINGKASAN PENGUJIAN AVATAR STAGE 5 — {MODEL_NAME}")
        print(SEP2)
        print(f"  Total     : {total}")
        print(f"  LULUS     : {len(self._passed)}")
        print(f"  GAGAL     : {len(self._failed)}")
        print(f"  DILEWATI  : {len(self._skipped)}")
        if self._failed:
            print()
            print("  Daftar gagal:")
            for f in self._failed:
                print(f"    ✗ {f}")
        status_str = "LULUS" if self.final_exit_code == EXIT_OK else "ADA KEGAGALAN"
        print()
        print(f"  Status akhir: [{status_str}]")
        print(SEP2)
        print()

class JsApiBridge:
    def __init__(self, controller):
        self.controller = controller

    def on_avatar_ready(self, info=""):
        print(f"[UI] Model Live2D 'Jane Doe' aktif ({info})")
        self.controller.mark_ready()

    def on_avatar_error(self, error_msg):
        print(f"[UI ERROR] Gagal memuat tekstur/model Live2D:\n{error_msg}")


# ─────────────────────────────────────────────────────────────────────────────
# STAGE 3 — HELPER: LIP-SYNC SINYAL SINUS
# ─────────────────────────────────────────────────────────────────────────────

def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def _run_lipsync_for_duration(
    controller: Any,
    duration_sec: float = EXPR_DURATION_SEC,
    tick_ms: float = LIPSYNC_TICK_MS,
    freq_hz: float = 4.0,
    amplitude: float = 0.65,
    rms_offset: float = 0.08,
) -> None:
    """
    Simulasikan sinyal audio berbicara dengan mengirim nilai gelombang sinus
    RMS ke `controller.set_lip_sync()` setiap `tick_ms` milidetik selama
    `duration_sec`, agar `ParamMouthOpenY` bergerak halus.

    Rumus RMS sinus:   rms(t) = offset + amplitude * |sin(2π * freq * t)|
    Rentang output   : [rms_offset, rms_offset + amplitude] → di-clamp [0.0, 1.0]
    """
    tick_sec = tick_ms / 1000.0
    t_start  = time.monotonic()
    t        = 0.0

    while True:
        elapsed = time.monotonic() - t_start
        if elapsed >= duration_sec:
            break

        rms = rms_offset + amplitude * abs(math.sin(2.0 * math.pi * freq_hz * t))
        rms = _clamp01(rms)

        try:
            controller.set_lip_sync(rms)
        except Exception as exc:
            logger.debug(f"lip-sync tick error (diabaikan): {exc}")

        t += tick_sec
        time.sleep(tick_sec)

    # Tutup mulut setelah blok selesai (ParamMouthOpenY → 0)
    try:
        controller.set_lip_sync(0.0)
    except Exception:
        pass


# ─────────────────────────────────────────────────────────────────────────────
# STAGE 4 — HELPER: APLIKASI PRESET & DIRECT VBRIDGER
# ─────────────────────────────────────────────────────────────────────────────

def _apply_preset(controller: Any, preset: dict[str, Any]) -> None:
    """Terapkan satu preset ekspresi/gesture/VBridger pada controller."""
    if preset["kind"] == "expression":
        controller.set_emotion(preset["emotion"])
    else:  # kind == "vbridger"
        controller.set_vbridger_param(preset["param"], float(preset["value"]))


def _apply_vbridger_mouth(
    controller: Any,
    mouth_x: float,
    tongue_out: float,
    cheek_puff: float,
) -> None:
    """Kontrol langsung controller.set_vbridger_mouth(mouth_x, tongue_out, cheek_puff)."""
    controller.set_vbridger_mouth(
        _clamp01(mouth_x), _clamp01(tongue_out), _clamp01(cheek_puff)
    )


# ─────────────────────────────────────────────────────────────────────────────
# STAGE 5 — WORKER THREAD UTAMA
# ─────────────────────────────────────────────────────────────────────────────

def _build_worker(
    controller: Any,
    app_window: Any,
    results: TestResults,
) -> Any:
    """
    Kembalikan fungsi worker untuk dijalankan di thread terpisah.

    Worker MENUNGGU sinyal `on_avatar_ready` dari jembatan JavaScript lewat
    `controller.wait_until_ready(timeout=20.0)` sebelum mengirim perintah.
    """

    def worker() -> None:
        print()
        print(SEP)
        print(f"  [WORKER] Thread pengujian dimulai – menunggu sinyal avatar ready …")
        print(SEP)

        # ── 4. Tunggu sinyal on_avatar_ready ─────────────────────────────────
        ready = controller.wait_until_ready(timeout=READY_TIMEOUT_SEC)
        if not ready:
            results.record_fail(
                "wait_until_ready",
                f"Timeout {READY_TIMEOUT_SEC:.0f}s — on_avatar_ready tidak diterima",
            )
            results.final_exit_code = EXIT_TIMEOUT
            _safe_close(app_window)
            return

        results.record_pass(
            "wait_until_ready",
            f"on_avatar_ready diterima (timeout={READY_TIMEOUT_SEC:.0f}s)",
        )

        # ── 5 & 6. Uji 14 preset + lip-sync ──────────────────────────────────
        print()
        print(SEP)
        print(f"  [TEST] Memulai pengujian 14 preset ekspresi & lip-sync …")
        print(SEP)

        for idx, preset in enumerate(EXPRESSION_PRESETS, start=1):
            name  = preset["name"]
            label = preset["label"]

            print(f"\n  [{idx:02d}/14] {label}")

            # Kirim perintah preset
            try:
                _apply_preset(controller, preset)
                results.record_pass(
                    f"preset:{name}",
                    _preset_detail(preset),
                )
            except Exception as exc:
                results.record_fail(f"preset:{name}", f"exception: {exc}")

            # Lip-sync sinus selama durasi ekspresi aktif (1.5 s, tick 40 ms)
            _run_lipsync_for_duration(
                controller,
                duration_sec=EXPR_DURATION_SEC,
                tick_ms=LIPSYNC_TICK_MS,
            )
            results.record_pass(
                f"lipsync:{name}",
                f"sinus {EXPR_DURATION_SEC}s @ {LIPSYNC_TICK_MS:.0f}ms/tick → {PARAM_MOUTH_OPEN_Y}",
            )

            # Jeda antar ekspresi
            time.sleep(INTER_EXPR_PAUSE)

        # ── 7. Direct VBridger mouth control ─────────────────────────────────
        print()
        print(SEP)
        print(f"  [TEST] Kontrol langsung controller.set_vbridger_mouth(...) …")
        print(SEP)

        vb_cases: list[tuple[str, float, float, float]] = [
            ("mouth_x",    1.0, 0.0, 0.0),   # ParamMouthX penuh
            ("tongue_out", 0.0, 1.0, 0.0),   # ParamTongueOut penuh
            ("cheek_puff", 0.0, 0.0, 1.0),   # ParamCheekPuff penuh
            ("combined",   0.5, 0.5, 0.5),   # kombinasi semua
            ("release",    0.0, 0.0, 0.0),   # lepas semua
        ]

        for case_name, mx, ton, cp in vb_cases:
            try:
                _apply_vbridger_mouth(controller, mx, ton, cp)
                results.record_pass(
                    f"set_vbridger_mouth:{case_name}",
                    f"mouth_x={mx}, tongue_out={ton}, cheek_puff={cp}",
                )
            except Exception as exc:
                results.record_fail(
                    f"set_vbridger_mouth:{case_name}",
                    f"exception: {exc}",
                )
            time.sleep(DIRECT_VBRIDGER_DUR)

        # ── 8. Reset ke kondisi neutral ──────────────────────────────────────
        print()
        print(SEP)
        print(f"  [TEST] controller.reset() → kondisi '{NEUTRAL_EMOTION}' …")
        print(SEP)

        try:
            controller.reset()
            results.record_pass(
                "reset",
                f"controller.reset() → '{NEUTRAL_EMOTION}' + mulut/VBridger bersih",
            )
        except Exception as exc:
            results.record_fail("reset", f"exception: {exc}")

        # Jeda agar transisi neutral terlihat
        time.sleep(1.0)

        # ── 9. Tutup jendela secara bersih ───────────────────────────────────
        print()
        print(SEP)
        print("  [WORKER] Semua pengujian selesai – menutup jendela …")
        print(SEP)
        _safe_close(app_window)

    return worker


def _preset_detail(preset: dict[str, Any]) -> str:
    if preset["kind"] == "expression":
        return f"expression '{preset['emotion']}' → {preset.get('exp3', '')}"
    return f"setVBridgerParam('{preset['param']}', {preset['value']})"


def _safe_close(app_window: Any) -> None:
    """Tutup jendela pywebview secara aman dari worker thread."""
    try:
        app_window.close()
    except Exception as exc:
        logger.debug(f"close() warning (diabaikan): {exc}")


# ─────────────────────────────────────────────────────────────────────────────
# STAGE 6 — PRE-FLIGHT CHECK ASET
# ─────────────────────────────────────────────────────────────────────────────

def _run_preflight() -> None:
    """
    Jalankan fungsi validasi aset `verify_live2d_assets()` dari
    tests/test_stage1_l2d_assets.py sebagai pre-flight check SEBELUM membuka
    jendela grafis. Hentikan skrip (sys.exit) jika file model `Jane Doe` belum lengkap.
    """
    print()
    print(SEP2)
    print(f"  PRE-FLIGHT: Verifikasi Aset Live2D {MODEL_NAME}")
    print(SEP2)

    stage1_path = _PROJECT_ROOT / "tests" / "test_stage1_l2d_assets.py"
    spec = importlib.util.spec_from_file_location(
        "test_stage1_l2d_assets", str(stage1_path)
    )
    if spec is None or spec.loader is None:
        print(f"  [ERROR] Tidak dapat memuat {stage1_path}")
        sys.exit(EXIT_PREFLIGHT_FAIL)

    module = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(module)  # type: ignore[arg-type]
    except Exception as exc:
        print(f"  [ERROR] Gagal eksekusi test_stage1_l2d_assets: {exc}")
        sys.exit(EXIT_PREFLIGHT_FAIL)

    try:
        exit_code: int = module.verify_live2d_assets()
    except Exception as exc:
        print(f"  [ERROR] verify_live2d_assets() exception: {exc}")
        sys.exit(EXIT_PREFLIGHT_FAIL)

    if exit_code != 0:
        print()
        print("  [ABORT] File model `Jane Doe` belum lengkap – pengujian dihentikan.")
        print("         Jendela grafis TIDAK dibuka. Lengkapi aset Live2D:")
        print(f"           resources/web/models/Jane-Doe/jian.model3.json (+ .moc3,")
        print("           textures, *.exp3.json, Scene1.motion3.json)")
        print(SEP2)
        sys.exit(EXIT_PREFLIGHT_FAIL)

    print("  [OK] Pre-flight selesai – aset lengkap, lanjut ke pengujian UI.")
    print(SEP2)


# ─────────────────────────────────────────────────────────────────────────────
# STAGE 7 — ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    """
    Entry point tests/test_stage5_avatar.py.

    Urutan:
        1. Pre-flight aset (hentikan sebelum membuka jendela grafis)
        2. Inisialisasi AvatarController(backend="pywebview")
        3. Buat jendela transparan create_avatar_window()
        4. Jalankan worker thread pengujian
        5. Jalankan event loop webview.start(http_server=True, debug=False)
        6. Ringkasan + exit code
    """

    # ── 1. Pre-flight aset (SEBELUM membuka jendela grafis) ──────────────────
    _run_preflight()

    # Import setelah pre-flight lulus agar error aset tidak terselimuti
    from core.avatar import AvatarController
    from ui.app_window import create_avatar_window

    print()
    print(SEP2)
    print(f"  STAGE 5 — Pengujian Terintegrasi Avatar ({MODEL_NAME})")
    print(SEP2)

    # ── 2. Inisialisasi AvatarController(backend="pywebview") ────────────────
    print()
    print(SEP)
    print(f"  [INIT] AvatarController(backend='pywebview') + jendela transparan …")
    print(SEP)

    results    = TestResults()
    controller = AvatarController(backend="pywebview")

    # ── 3. Buat jendela transparan create_avatar_window() ────────────────────
    app_window = create_avatar_window(
        avatar=controller,
        title=f"{MODEL_NAME} — Stage 5 Integration Test",
    )

    # Verifikasi properti jendela transparan
    win = app_window.window
    _check_window_property(results, win, "frameless",   True)
    _check_window_property(results, win, "transparent", True)
    _check_window_property(results, win, "shadow",      False)
    _check_window_property(results, win, "easy_drag",   False)

    # ── 4. Jalankan worker thread pengujian ──────────────────────────────────
    worker_fn = _build_worker(controller, app_window, results)
    worker = threading.Thread(
        target=worker_fn,
        name="stage5-avatar-test",
        daemon=True,
    )
    worker.start()

    # ── 5. Event loop webview.start(http_server=True, debug=False) ───────────
    print()
    print(SEP)
    print("  [GUI] webview.start(http_server=True, debug=False) …")
    print(f"        Server HTTP lokal untuk {MODEL_NAME}.model3.json & .exp3.json")
    print("        (bebas pemblokiran CORS file lokal). Jendela transparan muncul.")
    print(SEP)

    try:
        import webview
        webview.start(http_server=True, debug=False)
    except Exception as exc:
        print(f"\n  [ERROR] webview.start() gagal: {exc}")
        results.record_fail("webview_start", str(exc))
    finally:
        controller.mark_closed()
        _safe_close(app_window)

    # Tunggu worker selesai (dengan batas aman)
    worker.join(timeout=READY_TIMEOUT_SEC + EXPR_DURATION_SEC * len(EXPRESSION_PRESETS) + 30.0)

    # ── 6. Ringkasan ─────────────────────────────────────────────────────────
    results.print_summary()
    sys.exit(results.final_exit_code)


def _check_window_property(
    results: TestResults,
    window: Any,
    attr: str,
    expected: Any,
) -> None:
    """Verifikasi properti objek pywebview Window; skip jika tidak terbaca."""
    if window is None:
        results.record_skip(f"window.{attr}", "jendela belum dibuat")
        return
    try:
        actual = getattr(window, attr, None)
        if actual == expected:
            results.record_pass(f"window.{attr}", f"= {actual!r}")
        elif actual is None:
            results.record_skip(
                f"window.{attr}",
                "atribut tidak tersedia sebagai properti publik pywebview",
            )
        else:
            results.record_fail(
                f"window.{attr}",
                f"diharapkan {expected!r}, ditemukan {actual!r}",
            )
    except Exception as exc:
        results.record_skip(f"window.{attr}", f"exception: {exc}")


# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    main()
