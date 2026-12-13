"""
core/avatar.py — AvatarController: Thread-Safe Python-JS Bridge
================================================================
Menghubungkan pipeline Python (STT, LLM, Voice) dengan renderer avatar
HTML/JS di PyWebView secara thread-safe tanpa race condition maupun deadlock.

Method utama:
  - set_emotion(emotion)         -> window.setEmotion(...)
  - set_mouth_open(rms_value)    -> window.setMouthOpen(...)
  - set_mouth_from_rms(rms)      -> normalisasi RMS audio suara -> set_mouth_open(...)
  - show_subtitle(speaker, text) -> window.updateSubtitle(...)
  - set_status(status)           -> window.setStatus(...)

Gunakan:
    from core.avatar import AvatarController
    avatar = AvatarController()
    avatar.set_emotion("senang")
    avatar.show_subtitle("Jane Doe", "Halo semua!")
"""

from __future__ import annotations

import json
import threading
import time
from typing import Any, Optional

from loguru import logger

VALID_EMOTIONS: set[str] = {
    "netral",
    "senang",
    "malu",
    "cinta",
    "sapa",
    "pikir",
    "sombong",
    "melet",
    "cemberut",
    "kesal",
    "marah",
    "suram",
    "nangis",
    "kaget",
    "mimisan",
}

# Kondisi netral kanonik internal `netral`; `neutral` diterima sebagai alias.
# reset() memanggil set_emotion("neutral") yang memetakan ke `netral`.
NEUTRAL_EMOTION = "neutral"

_EMOTION_ALIASES: dict[str, str] = {
    "berpikir": "pikir",
    "sedih": "nangis",
    "bahagia": "senang",
    "gembira": "senang",
    "terkejut": "kaget",
    "bingung": "pikir",
    # Alias netral
    "neutral": "netral",
    "netral": "netral",
    "reset": "netral",
    "normal": "netral",
    # Alias 14 preset ekspresi & gesture model 简 (nama uji → kunci kanonik)
    "happy": "senang",
    "blush": "malu",
    "love": "cinta",
    "angry": "marah",
    "gloomy": "suram",
    "annoyed": "kesal",
    "cry": "nangis",
    "nosebleed": "mimisan",
    "hand_right": "sapa",
    "hand_left": "pikir",
    "shock": "kaget",
    "smug": "sombong",
    "playful": "melet",
    "pout": "cemberut",
    # Alias kunci ekspresi `.exp3.json` model 简 (nama file/Chinese → kunci kanonik)
    "星星眼": "senang",
    "脸红": "malu",
    "爱心眼": "cinta",
    "生气": "marah",
    "脸黑": "suram",
    "白眼": "kesal",
    "泪": "nangis",
    "血": "mimisan",
    "右手": "sapa",
    "左手": "pikir",
}

# Parameter VBridger (Live2D Cubism) yang diuji.
VBRIDGER_MOUTH_X = "ParamMouthX"
VBRIDGER_TONGUE_OUT = "ParamTongueOut"
VBRIDGER_CHEEK_PUFF = "ParamCheekPuff"
VBRIDGER_SWITCH_21 = "ParamSwitch21"
VBRIDGER_MOUTH_OPEN_Y = "ParamMouthOpenY"

# Parameter VBridger yang dibersihkan saat reset().
_VBRIDGER_RESET_PARAMS: tuple[str, ...] = (
    VBRIDGER_MOUTH_X,
    VBRIDGER_TONGUE_OUT,
    VBRIDGER_CHEEK_PUFF,
    VBRIDGER_SWITCH_21,
    VBRIDGER_MOUTH_OPEN_Y,
)


class AvatarController:
    """
    Pengendali avatar 2D berbasis PyWebView window.evaluate_js(...).

    Seluruh pemanggilan dari background thread aman terhadap kondisi belum siap
    atau jendela sedang ditutup, serta menghindari deadlock dengan tidak menahan
    lock saat memanggil evaluate_js.
    """

    def __init__(
        self,
        backend: str = "pywebview",
        mouth_min_interval_sec: float = 0.022,
    ) -> None:
        self.backend: str = str(backend or "pywebview").strip().lower()
        if self.backend != "pywebview":
            logger.warning(
                f"Backend '{backend}' belum didukung; memakai 'pywebview'."
            )
            self.backend = "pywebview"

        self._window: Any = None
        self._state_lock = threading.Lock()
        self._ready_event = threading.Event()
        self._closed_event = threading.Event()
        self._mouth_min_interval_sec = max(0.0, float(mouth_min_interval_sec))
        self._last_mouth_ts: float = 0.0

    # ------------------------------------------------------------------
    # Lifecycle bindings (dipanggil oleh DesktopAppWindow)
    # ------------------------------------------------------------------

    def attach_window(self, window: Any) -> None:
        """Pasang objek pywebview Window sebelum atau saat startup."""
        with self._state_lock:
            self._window = window
            self._closed_event.clear()

    def mark_ready(self) -> None:
        """Tandai bahwa DOM & avatar.js telah selesai dimuat."""
        self._ready_event.set()
        logger.debug("AvatarController siap menerima perintah JS.")

    def mark_closed(self) -> None:
        """Tandai bahwa jendela telah ditutup agar background thread berhenti aman."""
        self._closed_event.set()
        self._ready_event.clear()
        with self._state_lock:
            self._window = None
        logger.debug("AvatarController ditutup.")

    @property
    def is_ready(self) -> bool:
        return self._ready_event.is_set() and not self._closed_event.is_set()

    def wait_until_ready(self, timeout: Optional[float] = 10.0) -> bool:
        """Tunggu hingga halaman avatar siap menerima evaluate_js."""
        return self._ready_event.wait(timeout=timeout)

    # ------------------------------------------------------------------
    # Safe JS evaluator
    # ------------------------------------------------------------------

    def _eval_js(self, script: str) -> None:
        """
        Eksekusi kode JavaScript pada jendela PyWebView secara aman.
        Lock dilepas sebelum evaluate_js dipanggil agar tidak deadlock dengan GUI thread.
        """
        if self._closed_event.is_set() or not self._ready_event.is_set():
            return

        with self._state_lock:
            win = self._window

        if win is None or self._closed_event.is_set():
            return

        try:
            win.evaluate_js(script)
        except Exception as e:
            # Selama shutdown jendela, evaluate_js bisa melempar error UI thread; abaikan aman
            if not self._closed_event.is_set():
                logger.debug(f"evaluate_js dilewati/error: {e}")

    # ------------------------------------------------------------------
    # Kontrol Avatar & Mini-HUD
    # ------------------------------------------------------------------

    def set_emotion(self, emotion: str) -> None:
        """
        Ubah ekspresi wajah karakter.
        Mendukung seluruh 15 tag ekspresi Jane Doe (fallback: netral).
        """
        normalized = str(emotion or "netral").strip().lower()
        normalized = _EMOTION_ALIASES.get(normalized, normalized)
        if normalized not in VALID_EMOTIONS:
            logger.warning(f"Emosi '{emotion}' tidak dikenal, fallback ke 'netral'.")
            normalized = "netral"

        self._eval_js(f"window.setEmotion && window.setEmotion({json.dumps(normalized)});")

    def set_mouth_open(self, rms_value: float, *, gain: float = 1.0) -> None:
        """
        Gerakkan bukaan mulut avatar (0.0 sampai 1.0) dengan rate-limiting ringan
        agar UI thread tetap responsif saat lip-sync berjalan di background thread.
        """
        try:
            val = float(rms_value) * float(gain)
        except (TypeError, ValueError):
            val = 0.0

        clamped = max(0.0, min(1.0, val))

        now = time.monotonic()
        with self._state_lock:
            # Selalu izinkan nilai 0.0 (menutup mulut) agar tidak tertinggal terbuka
            if clamped > 0.005 and (now - self._last_mouth_ts) < self._mouth_min_interval_sec:
                return
            self._last_mouth_ts = now

        self._eval_js(f"window.setMouthOpen && window.setMouthOpen({clamped:.4f});")

    def set_mouth_from_rms(
        self,
        rms_value: float,
        gain: float = 5.5,
        noise_floor: float = 0.012,
    ) -> None:
        """
        Konversi amplitudo RMS blok audio mentah dari core/voice.py ke rentang [0.0, 1.0]
        dengan noise gate ringan sebelum memanggil set_mouth_open.
        """
        try:
            rms = float(rms_value)
        except (TypeError, ValueError):
            rms = 0.0

        if rms <= noise_floor:
            normalized = 0.0
        else:
            normalized = min(1.0, (rms - noise_floor) * gain)

        self.set_mouth_open(normalized)

    def set_cursor_target(self, x: float, y: float) -> None:
        """
        Kirim target kursor ternormalisasi (`[-1.0, 1.0]`, `+Y` mengarah ke atas)
        ke JavaScript `window.setCursorTarget(x, y)` untuk pelacakan mata/kepala.

        Nilai di-*clamp*; nilai tak valid -> 0.0. Interpolasi halus dilakukan
        sisi JS (lerp ~0.15/frame). Thread-safe; aman dipanggil ~25 FPS.
        """
        try:
            nx = max(-1.0, min(1.0, float(x)))
        except (TypeError, ValueError):
            nx = 0.0
        try:
            ny = max(-1.0, min(1.0, float(y)))
        except (TypeError, ValueError):
            ny = 0.0
        self._eval_js(f"window.setCursorTarget && window.setCursorTarget({nx:.4f}, {ny:.4f});")

    def set_lip_sync(self, rms_value: float, *, gain: float = 1.0) -> None:
        """
        Sinkronisasi bibir (lip-sync) dari nilai RMS audio.

        Menerima nilai RMS (mis. gelombang sinus RMS yang dikirim tiap 40 ms),
        men-clamp ke rentang [0.0, 1.0], lalu meneruskan ke
        `window.setMouthOpen(...)` → parameter `ParamMouthOpenY` Live2D.
        Kemulusan gerakan dihasilkan rate-limiting ringan di `set_mouth_open`
        ditambah smoothing sisi JS, sehingga `ParamMouthOpenY` bergerak halus.
        """
        try:
            rms = float(rms_value) * float(gain)
        except (TypeError, ValueError):
            rms = 0.0

        clamped = max(0.0, min(1.0, rms))
        self.set_mouth_open(clamped)

    # ------------------------------------------------------------------
    # Parameter VBridger (Live2D Cubism)
    # ------------------------------------------------------------------

    def set_vbridger_param(self, name: str, value: float) -> None:
        """Set satu parameter VBridger/Cubism langsung (mis. ParamSwitch21)."""
        param = json.dumps(str(name or ""), ensure_ascii=False)
        try:
            val = float(value)
        except (TypeError, ValueError):
            val = 0.0
        self._eval_js(
            f"window.setVBridgerParam && window.setVBridgerParam({param}, {val:.4f});"
        )

    def set_vbridger_mouth(
        self,
        mouth_x: float,
        tongue_out: float,
        cheek_puff: float,
    ) -> None:
        """
        Kontrol langsung parameter VBridger mulut sekaligus.

        Argumen (rentang 0.0 – 1.0, di-clamp):
            mouth_x    : ParamMouthX    – deformasi sudut mulut
            tongue_out : ParamTongueOut – julurkan lidah
            cheek_puff : ParamCheekPuff – kembungkan pipi
        """
        try:
            mx = max(0.0, min(1.0, float(mouth_x)))
        except (TypeError, ValueError):
            mx = 0.0
        try:
            ton = max(0.0, min(1.0, float(tongue_out)))
        except (TypeError, ValueError):
            ton = 0.0
        try:
            cp = max(0.0, min(1.0, float(cheek_puff)))
        except (TypeError, ValueError):
            cp = 0.0

        self._eval_js(
            f"window.setVBridgerMouth && "
            f"window.setVBridgerMouth({mx:.4f}, {ton:.4f}, {cp:.4f});"
        )

    # ------------------------------------------------------------------
    # Reset
    # ------------------------------------------------------------------

    def reset(self) -> None:
        """
        Kembalikan avatar ke kondisi `neutral` (`netral`).

        - ekspresi/gesture → netral
        - mulut ditutup (ParamMouthOpenY = 0)
        - parameter VBridger mulut & switch dibersihkan
        - status HUD dikembalikan ke 'Siap'
        """
        self.set_emotion(NEUTRAL_EMOTION)  # 'neutral' → netral
        self.set_mouth_open(0.0)
        self.set_lip_sync(0.0)
        self.set_vbridger_mouth(0.0, 0.0, 0.0)
        for param in _VBRIDGER_RESET_PARAMS:
            self.set_vbridger_param(param, 0.0)
        self._eval_js("window.resetAvatar && window.resetAvatar();")
        self.set_status("Siap")

    def show_subtitle(self, speaker: str, text: str) -> None:
        """Perbarui teks subtitle percakapan pada Floating Mini-HUD."""
        sp = json.dumps(str(speaker or ""), ensure_ascii=False)
        tx = json.dumps(str(text or ""), ensure_ascii=False)
        self._eval_js(f"window.updateSubtitle && window.updateSubtitle({sp}, {tx});")

    def set_status(self, status: str) -> None:
        """Perbarui indikator status pada Floating Mini-HUD."""
        st = json.dumps(str(status or "Siap"), ensure_ascii=False)
        self._eval_js(f"window.setStatus && window.setStatus({st});")

    def set_muted_ui(self, muted: bool) -> None:
        """Sinkronkan tampilan tombol Mute/Unmute di HUD dari Python."""
        flag = "true" if muted else "false"
        self._eval_js(f"window.setMutedState && window.setMutedState({flag});")

    def set_ui_mode(self, mode: str) -> None:
        """Synchronize the frontend UI mode ('window' or 'overlay') without reloading Live2D."""
        normalized = "overlay" if str(mode or "").strip().lower() == "overlay" else "window"
        self._eval_js(f"window.setUiMode && window.setUiMode({json.dumps(normalized)});")

    def add_chat_entry(
        self,
        role: str,
        speaker: str,
        text: str,
        jp_text: str = "",
        emotion: str = "",
    ) -> None:
        """Append a bilingual conversation entry to the Windowed chat log."""
        role_js = json.dumps(str(role or "assistant"), ensure_ascii=False)
        sp_js = json.dumps(str(speaker or ""), ensure_ascii=False)
        tx_js = json.dumps(str(text or ""), ensure_ascii=False)
        jp_js = json.dumps(str(jp_text or ""), ensure_ascii=False)
        emo_js = json.dumps(str(emotion or ""), ensure_ascii=False)
        self._eval_js(
            f"window.addChatEntry && window.addChatEntry({role_js}, {sp_js}, {tx_js}, {jp_js}, {emo_js});"
        )

    def sync_settings(self, settings: dict[str, Any]) -> None:
        """Push backend settings snapshot to the Windowed settings sidebar."""
        payload = json.dumps(settings or {}, ensure_ascii=False)
        self._eval_js(f"window.syncSettings && window.syncSettings({payload});")

    def load_model(self, model_url: str) -> None:
        """Muat model Live2D (.model3.json) dari URL lokal."""
        if not model_url:
            return
        url_js = json.dumps(str(model_url), ensure_ascii=False)
        self._eval_js(f"window.loadAvatarModel && window.loadAvatarModel({url_js});")

    def set_character_profile(self, profile: dict[str, Any]) -> None:
        """Ganti model Live2D + mode ekspresi di frontend secara sinkron."""
        if not isinstance(profile, dict) or not profile:
            return
        payload = json.dumps(profile, ensure_ascii=False)
        self._eval_js(
            f"window.setCharacterProfile && window.setCharacterProfile({payload});"
        )
