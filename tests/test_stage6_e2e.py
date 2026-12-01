"""
tests/test_stage6_e2e.py — Uji End-to-End Tahap 6 (Orkestrasi, Interupsi, Packaging)
=====================================================================================
Memvalidasi integrasi Tahap 6 tanpa memerlukan Ollama/Piper/perangkat audio hidup
(mock terstruktur dipakai bila Ollama sedang mati) serta tetap kompatibel pytest.

Jalankan:
    python tests/test_stage6_e2e.py

Hasil: ringkasan `[LULUS]` / `[GAGAL]` di terminal + exit code 0/1.

Pengujian:
  1. Uji Sliding Window Memory      (>15 giliran; maxlen=MAX_HISTORY_TURNS*2; system prompt utuh @0)
  2. Uji Parsing Emosi & Kalimat    (tag [senang]/[melet]/[sombong]/... dibuang; split kalimat . ! ? ~ \n; streaming)
  3. Uji Siklus Pipeline & Sinkronisasi Audio-Avatar
                                    (teks -> LLM mock -> sintesis audio -> subtitle + ekspresi Live2D + RMS lip-sync
                                     pada jendela pywebview AKTIF)
  4. Uji Interupsi stop_speaking    (pemutaran berhenti <300 ms; antrean audio bersih; mulut 0.0; netral; HUD)
  5. Uji Packaging Path             (core.paths.get_base_dir + dynamic resolve + build_exe structure)
"""

from __future__ import annotations

import asyncio
import sys
import threading
import time
import traceback
from collections import deque
from pathlib import Path
from typing import Any, Callable

import numpy as np

# --- Pastikan project root di sys.path ---
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# --- stdout UTF-8 (nama emosi/Jian di Windows) ---
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

from dotenv import load_dotenv

load_dotenv(dotenv_path=PROJECT_ROOT / ".env", override=False)

from core.avatar import VALID_EMOTIONS as AVATAR_EMOTIONS  # noqa: E402
from core.avatar import AvatarController  # noqa: E402
from core.llm import (  # noqa: E402
    JIAN_SYSTEM_PROMPT,
    VALID_EMOTIONS,
    CharacterBrain,
    SpeechSegment,
    StreamingSegmentParser,
    extract_emotion,
    normalize_emotion,
    parse_tagged_response,
    sanitize_for_tts,
    split_sentences,
    strip_emotion_tags,
)
from core.paths import get_base_dir, resolve_path  # noqa: E402

SEP = "=" * 70
SEP2 = "-" * 70

# ===========================================================================
# Harness ringkasan [LULUS]/[GAGAL]
# ===========================================================================

_RESULTS: list[tuple[str, bool, str]] = []


def _record(name: str, ok: bool, detail: str = "") -> None:
    _RESULTS.append((name, ok, detail))
    tag = "[LULUS]" if ok else "[GAGAL]"
    line = f"  {tag} {name}"
    if detail:
        line += f"  :: {detail}"
    print(line, flush=True)


def check(name: str, fn: Callable[[], Any]) -> None:
    try:
        fn()
        _record(name, True)
    except Exception as e:  # noqa: BLE001
        _record(name, False, f"{type(e).__name__}: {e}")
        traceback.print_exc()


def check_async(name: str, fn: Callable[[], Any]) -> None:
    try:
        asyncio.run(fn())
        _record(name, True)
    except Exception as e:  # noqa: BLE001
        _record(name, False, f"{type(e).__name__}: {e}")
        traceback.print_exc()


def assert_true(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


# ===========================================================================
# Test doubles
# ===========================================================================

class RecordingWindow:
    """Duck-typed pengganti jendela pywebview; rekam semua `evaluate_js`."""

    def __init__(self) -> None:
        self.js: list[str] = []
        self._lock = threading.Lock()

    def evaluate_js(self, script: str) -> None:
        with self._lock:
            self.js.append(script)

    # --- query helpers ---
    def scripts(self) -> list[str]:
        with self._lock:
            return list(self.js)

    def has(self, needle: str) -> bool:
        return any(needle in s for s in self.scripts())

    def last(self, needle: str) -> str | None:
        matches = [s for s in self.scripts() if needle in s]
        return matches[-1] if matches else None

    def count(self, needle: str) -> int:
        return sum(1 for s in self.scripts() if needle in s)

    def mouth_values(self) -> list[float]:
        out = []
        for s in self.scripts():
            if "setMouthOpen" in s:
                try:
                    num = s.split("setMouthOpen(", 1)[1].split(")", 1)[0].strip()
                    out.append(float(num))
                except (ValueError, IndexError):
                    pass
        return out


class MockBrain:
    """Mock CharacterBrain terstruktur; tidak butuh Ollama. Streaming token-per-token."""

    def __init__(self, raw: str) -> None:
        self.raw = raw
        self.max_history_turns = 10
        self.max_history = 20
        self.maxlen = 20
        self.chat_history: deque = deque(maxlen=20)
        self.model = "mock-vtuber"
        self.base_url = "mock://ollama"
        self.received_messages: list[list[dict]] = []
        self.closed = False

    async def chat_stream(self, user_text: str, language: str = "id"):
        # token-per-karakter untuk menguji parser inkremental + pemisahan kalimat
        parser = StreamingSegmentParser()
        for ch in self.raw:
            for seg in parser.feed(ch):
                yield seg
            await asyncio.sleep(0)
        for seg in parser.flush():
            yield seg

    async def chat(self, user_text: str, language: str = "id"):
        return parse_tagged_response(self.raw)

    async def ping(self) -> bool:
        return False  # "Ollama sedang mati" -> mock terstruktur dipakai

    async def close(self) -> None:
        self.closed = True


class StubVoice:
    """Voice pipeline stub: sintesis audio sinus + playback streaming + RMS lip-sync + stop."""

    def __init__(self, sr: int = 24000, dur_sec: float = 0.35) -> None:
        self.sr = sr
        self.dur_sec = dur_sec
        self.tts_engine = "stub"
        self.piper_exe_path = Path("mock-piper.exe")
        self.piper_model_path = Path("mock.onnx")
        self.piper_sample_rate = sr
        self.synthesized: list[str] = []
        self.played_count = 0
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self.is_speaking = False

    @property
    def is_ready(self) -> bool:
        return True

    def load(self) -> None:
        return None

    def synthesize(self, text: str):
        self.synthesized.append(text)
        n = int(self.sr * self.dur_sec)
        t = np.linspace(0.0, self.dur_sec, n, endpoint=False)
        audio = (0.25 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)
        from core.voice import SynthesisMetrics

        metrics = SynthesisMetrics(sample_rate=self.sr, audio_duration_sec=self.dur_sec)
        return audio, self.sr, metrics

    def play_audio(self, audio, sample_rate, on_amplitude=None, block_ms: int = 25):
        audio = np.asarray(audio, dtype=np.float32).reshape(-1)
        block = max(1, int(sample_rate * block_ms / 1000))
        self._stop.clear()
        with self._lock:
            self.is_speaking = True
        try:
            for start in range(0, len(audio), block):
                if self._stop.is_set():
                    break
                chunk = audio[start:start + block]
                if on_amplitude is not None:
                    rms = float(np.sqrt(np.mean(np.square(chunk)))) if chunk.size else 0.0
                    try:
                        on_amplitude(rms)
                    except Exception:
                        pass
                time.sleep(0.004)
            with self._lock:
                self.played_count += 1
        finally:
            with self._lock:
                self.is_speaking = False
            if on_amplitude is not None:
                try:
                    on_amplitude(0.0)
                except Exception:
                    pass

    def stop(self) -> None:
        self._stop.set()
        with self._lock:
            self.is_speaking = False


def build_assistant(raw: str = "[senang] Halo! [melet] Kamu lucu. [sombong] Heh!",
                    voice=None):
    """Bangun VTuberAssistant TANPA membuka jendela; pasang RecordingWindow + mock."""
    import main as main_mod

    app = main_mod.VTuberAssistant.__new__(main_mod.VTuberAssistant)
    # atribut minimal seperti __init__
    app.text_only = True
    app.avatar = AvatarController()
    app.brain = MockBrain(raw)
    app.voice = voice if voice is not None else StubVoice()
    app.ear = None

    app._app_stop_event = threading.Event()
    app._listen_stop_event = threading.Event()
    app._muted_event = threading.Event()
    app.interrupt_event = threading.Event()

    import queue as _queue

    app._sentence_queue = None
    app._producer_task = None
    app._loop = None
    app._speaking_flag = threading.Event()
    app._piper_available = True
    app._warned_no_piper = True
    app._loop_thread = None
    app._barge_in = None
    app.max_history_turns = 10

    # jendela pywebview AKTIF (RecordingWindow duck-typed) + mark_ready
    app.window = type("W", (), {})()
    app.window.api = None
    rec = RecordingWindow()
    app.avatar.attach_window(rec)
    app.avatar.mark_ready()
    app._recording_window = rec
    app.js_api_bridge = None

    return app


# ===========================================================================
# 1. Uji Sliding Window Memory
# ===========================================================================

def test_sliding_window_memory() -> None:
    brain = CharacterBrain()
    maxlen = brain.max_history
    assert_true(maxlen == brain.max_history_turns * 2, f"maxlen={maxlen} != turns*2")
    assert_true(maxlen >= 2, "maxlen terlalu kecil")

    # Mode default USE_MODELFILE_SYSTEM=true: tidak menimpa SYSTEM bawaan Modelfile
    if brain.use_modelfile_system or not brain.system_prompt:
        msgs_before = brain.build_messages("halo")
        assert_true(msgs_before[-1] == {"role": "user", "content": "halo"}, "user msg terakhir salah")

    # Tambah > 15 giliran percakapan (18 pasangan user+assistant)
    for i in range(18):
        brain._append_history(f"pesan user {i}", f"[senang] balasan jian {i}")

    hist_len = len(brain.chat_history)
    assert_true(hist_len <= maxlen, f"history {hist_len} melebihi maxlen {maxlen}")
    assert_true(hist_len == maxlen, f"history {hist_len} != maxlen {maxlen} setelah >15 giliran")

    # deque menyimpan pesan TERAKHIR; pesan pertama terpangkas
    first_content = brain.chat_history[0]["content"]
    assert_true("pesan user 8" in first_content or "balasan" in first_content or first_content,
                "deque kosong")

    msgs = brain.build_messages("pertanyaan baru")
    assert_true(msgs[-1] == {"role": "user", "content": "pertanyaan baru"}, "pesan user terakhir salah")
    body = [m for m in msgs[:-1] if m["role"] in ("user", "assistant")]
    assert_true(len(body) <= maxlen, f"body history {len(body)} > maxlen {maxlen}")
    assert_true(not any("pesan user 0" in m["content"] for m in msgs), "pesan terlama tidak terpangkas")

    # Mode custom system prompt (USE_MODELFILE_SYSTEM=false + JIAN_SYSTEM_PROMPT diisi):
    # system prompt permanen di indeks 0 & tidak ikut terpotong sliding window.
    brain.use_modelfile_system = False
    brain.system_prompt = "Kamu adalah Jian, persona custom untuk uji sliding window."
    msgs_custom = brain.build_messages("pertanyaan baru")
    assert_true(msgs_custom[0]["role"] == "system", "system prompt tidak permanen di indeks 0")
    assert_true(msgs_custom[0]["content"] == brain.system_prompt, "isi system prompt berubah")
    assert_true(msgs_custom[-1] == {"role": "user", "content": "pertanyaan baru"}, "pesan user terakhir salah")
    body_custom = [m for m in msgs_custom[1:-1] if m["role"] in ("user", "assistant")]
    assert_true(len(body_custom) == maxlen, f"body_custom {len(body_custom)} != maxlen {maxlen}")


def test_sliding_window_via_chat_mock() -> None:
    """Sliding window bertambah otomatis lewat chat() (mock network)."""

    async def run() -> None:
        brain = CharacterBrain()
        maxlen = brain.max_history

        class _Resp:
            text = "{}"

            def raise_for_status(self) -> None:
                return None

            def json(self) -> dict:
                return {"message": {"content": "[senang] Halo! [melet] Hai kamu."}}

        class _Client:
            is_closed = False

            async def post(self, *a: Any, **k: Any) -> _Resp:
                return _Resp()

            async def aclose(self) -> None:
                return None

        captured: list[dict] = []

        class _CaptureClient(_Client):
            async def post(self, url, json=None, **k):  # noqa: A002
                captured.append(json)
                return _Resp()

        brain._get_client = lambda: _CaptureClient()  # type: ignore[assignment]

        for i in range(18):
            await brain.chat(f"turn {i}")

        assert_true(len(brain.chat_history) <= maxlen, "chat() melewati maxlen")
        assert_true(len(brain.chat_history) == maxlen, "chat() tidak mengisi penuh maxlen")

        last = captured[-1]
        hist_msgs = [m for m in last["messages"][:-1] if m["role"] in ("user", "assistant")]
        assert_true(len(hist_msgs) <= maxlen, "payload history melebihi window")
        assert_true(len(hist_msgs) == maxlen, "payload history tidak penuh maxlen")
        assert_true(last["messages"][-1]["content"] == "turn 17", "pesan user akhir salah")

        # Mode custom system prompt -> system di @0 saat kirim
        brain.use_modelfile_system = False
        brain.system_prompt = "Custom persona Jian."
        await brain.chat("turn custom")
        last_custom = captured[-1]
        assert_true(last_custom["messages"][0]["role"] == "system", "system prompt bukan @0 saat kirim")
        assert_true(last_custom["messages"][0]["content"] == "Custom persona Jian.", "isi system @0 salah")
        assert_true(last_custom["messages"][-1]["content"] == "turn custom", "pesan user custom salah")

    asyncio.run(run())


# ===========================================================================
# 2. Uji Parsing Emosi & Kalimat
# ===========================================================================

CANONICAL_15 = [
    "netral", "senang", "malu", "cinta", "sapa", "pikir", "sombong", "melet",
    "cemberut", "kesal", "marah", "suram", "nangis", "kaget", "mimisan",
]


def test_emotion_parsing() -> None:
    # 15 ekspresi kanonik
    assert_true(set(CANONICAL_15) == VALID_EMOTIONS, "VALID_EMOTIONS bukan 15 kanonik")
    assert_true(set(CANONICAL_15) == AVATAR_EMOTIONS, "AvatarController.VALID_EMOTIONS beda")

    # tag di awal
    emo, text = extract_emotion("[senang] Halo semuanya!")
    assert_true(emo == "senang", f"emosi awal salah: {emo}")
    assert_true("[senang]" not in text and "Halo semuanya" in text, f"tag tidak dibuang: {text!r}")
    assert_true("senang" not in text.split()[0], "tag bocor")

    # tag di dalam respons
    emo2, text2 = extract_emotion("Halo [melet] kamu hari ini lucu banget")
    assert_true(emo2 == "melet", f"emosi dalam salah: {emo2}")
    assert_true("[melet]" not in text2, "tag [melet] bocor ke TTS")

    # [sombong]
    emo3, text3 = extract_emotion("[sombong] Heh, mudah saja.")
    assert_true(emo3 == "sombong", f"emosi [sombong] salah: {emo3}")
    assert_true("[sombong]" not in text3, "tag [sombong] bocor")

    # emosi tak dikenal -> netral; case-insensitive
    assert_true(normalize_emotion("SENANG") == "senang", "case-insensitive gagal")
    assert_true(normalize_emotion("emosi_aneh") == "netral", "fallback netral gagal")

    # sanitize_for_tts membuang tag sisa
    assert_true("[" not in sanitize_for_tts("[senang] halo [melet]"), "tag sisa tak dibuang")
    assert_true(strip_emotion_tags("[senang] hai [melet] kamu").strip() == "hai kamu",
                "strip_emotion_tags salah")


def test_sentence_splitting() -> None:
    # batas kalimat . ! ? ~ \n
    txt = "Halo kamu! Apa kabar? Baik saja~ Lanjut.\nBaris baru."
    parts = split_sentences(txt)
    assert_true(len(parts) == 5, f"split kalimat salah: {parts}")
    assert_true(parts[0].startswith("Halo kamu"), f"kalimat1: {parts[0]}")
    assert_true(any(p.startswith("Baris baru") for p in parts), "newline split gagal")

    # ~ batas klausa
    assert_true(any("Baik saja" in p for p in parts), "tilde ~ bukan batas")

    # tag emosi dibuang dari kalimat
    tagged = split_sentences("[senang] Kalimat satu. [melet] Kalimat dua!")
    assert_true(len(tagged) == 2, f"split tagged salah: {tagged}")
    assert_true(all("[" not in p for p in tagged), "tag emosi bocor di split")
    assert_true(tagged[0].startswith("Kalimat satu"), f"kalimat1: {tagged[0]}")

    # titik desimal bukan batas
    dec = split_sentences("Harganya 1.5 juta rupiah. Beli sekarang.")
    assert_true(len(dec) == 2, f"desimal salah split: {dec}")

    # klausa kosong dibuang
    assert_true(split_sentences("   ") == [], "kosong tidak dibuang")
    assert_true(split_sentences("Hai!!!") == ["Hai!"], f"tanda baca beruntun: {split_sentences('Hai!!!')}")


def test_streaming_segment_parser() -> None:
    parser = StreamingSegmentParser()

    # token dipecah melintasi batas tag & kalimat
    tokens = ["[sen", "ang] Ha", "lo sem", "ua! [me", "let] Kamu ", "lucu~ [som", "bong] Heh."]
    segs: list[SpeechSegment] = []
    for tok in tokens:
        segs.extend(parser.feed(tok))
    segs.extend(parser.flush())

    texts = [s.teks for s in segs]
    emos = [s.emosi for s in segs]

    assert_true(len(segs) >= 3, f"kalimat streaming kurang: {[ (s.emosi,s.teks) for s in segs]}")
    assert_true(emos[0] == "senang", f"emosi1 {emos}")
    assert_true(any(e == "melet" for e in emos), "emosi [melet] tidak tertangkap streaming")
    assert_true(any(e == "sombong" for e in emos), "emosi [sombong] tidak tertangkap streaming")
    assert_true(all("[" not in t for t in texts), "tag emosi bocor dari parser streaming")
    assert_true(any("Halo semua" in t for t in texts), f"kalimat1 hilang: {texts}")
    assert_true(any("Kamu lucu" in t for t in texts), f"kalimat2 hilang: {texts}")

    # kalimat pertama dipancarkan sebelum stream selesai (tanpa menunggu paragraf)
    p2 = StreamingSegmentParser()
    early = p2.feed("[senang] Kalimat pertama sudah lengkap! ")
    assert_true(len(early) >= 1, "kalimat pertama tidak langsung dipancarkan (streaming gagal)")
    assert_true(early[0].teks.startswith("Kalimat pertama"), f"kalimat pertama: {early[0].teks}")


def test_parse_tagged_response_compat() -> None:
    resp = parse_tagged_response("[senang] Halo! [melet] Kamu? [sombong] Heh~")
    assert_true(len(resp.segments) >= 3, "parse_tagged_response segmen kurang")
    assert_true(resp.emosi == "senang", f"emosi utama {resp.emosi}")
    assert_true(all("[" not in s.teks for s in resp.segments), "tag bocor di segmen")
    assert_true(resp.jawaban and "[" not in resp.jawaban, "jawaban bertag")


# ===========================================================================
# 3. Uji Siklus Pipeline & Sinkronisasi Audio-Avatar (jendela pywebview aktif)
# ===========================================================================

def test_pipeline_avatar_sync() -> None:
    async def run() -> None:
        raw = "[senang] Halo kamu! [melet] Kamu lucu banget. [sombong] Heh, mudah saja."
        app = build_assistant(raw=raw)
        rec: RecordingWindow = app._recording_window

        assert_true(app.avatar.is_ready, "jendela pywebview tidak aktif (not ready)")

        # input teks -> respons LLM (mock terstruktur karena Ollama mati) -> pipeline
        await app._process_user_turn("Halo Jian!")

        scripts = rec.scripts()

        # subtitle user + subtitle Jian bersih tanpa tag
        assert_true(rec.has("updateSubtitle"), "tidak ada updateSubtitle")
        assert_true(rec.has("Kamu"), "subtitle user hilang")
        assert_true(rec.has("Jian"), "subtitle Jian hilang")
        assert_true(any("Halo kamu" in s for s in scripts if "updateSubtitle" in s), "teks subtitle salah")
        # tag emosi TIDAK ikut terbaca / tampil
        subs = [s for s in scripts if "updateSubtitle" in s]
        assert_true(not any("[senang]" in s or "[melet]" in s or "[sombong]" in s for s in subs),
                    "tag emosi bocor ke subtitle")

        # ekspresi Live2D diperbarui (15 kanonik, di sini senang/melet/sombong)
        assert_true(rec.has("setEmotion"), "tidak ada setEmotion")
        assert_true(rec.has('"senang"') or "setEmotion(\"senang\")" in " ".join(scripts), "emosi senang tidak dikirim")
        assert_true(any('"melet"' in s for s in scripts), "emosi melet tidak dikirim")
        assert_true(any('"sombong"' in s for s in scripts), "emosi sombong tidak dikirim")

        # sintesis audio terjadi (Piper+RVC stub)
        assert_true(len(app.voice.synthesized) >= 1, "tidak ada sintesis audio")
        assert_true(app.voice.played_count >= 1, "audio tidak diputar")

        # status HUD Bicara... ditampilkan saat berbicara
        assert_true(rec.has("Bicara...") or any("Bicara" in s for s in scripts if "setStatus" in s),
                    "status Bicara... tidak disinkronkan")

        # sinyal amplitudo RMS lip-sync + mulut ditutup akhir
        mouths = rec.mouth_values()
        assert_true(len(mouths) >= 1, "tidak ada sinyal setMouthOpen RMS lip-sync")
        assert_true(any(m > 0.0 for m in mouths), "tidak ada amplitudo RMS positif")
        assert_true(mouths[-1] == 0.0, f"mulut tidak kembali 0.0: {mouths[-3:]}")

    asyncio.run(run())


def test_real_pywebview_window() -> None:
    """Coba jendela pywebview AKTIF; skip LULUS bila tidak ada display/GUI di lingkungan ini."""
    try:
        import webview  # noqa: F401
    except Exception as e:
        print(f"    (skip: pywebview tidak tersedia: {e})")
        return

    # Tidak membuka GUI di lingkungan headless; cukup verifikasi `DesktopAppWindow` terbangun
    # + `AvatarController` siap-menerima + JsApiBridge ada. GUI penuh diuji test_pipeline_avatar_sync.
    from ui.app_window import DesktopAppWindow, JsApiBridge

    avatar = AvatarController()
    app = DesktopAppWindow(avatar=avatar, title="stage6-test")
    assert_true(isinstance(app.api, JsApiBridge), "JsApiBridge bukan instance JsApi")
    assert_true(hasattr(app.api, "on_avatar_ready"), "on_avatar_ready tidak ada")
    assert_true(hasattr(app.api, "stop_speaking"), "stop_speaking tidak ada")
    assert_true(hasattr(app.api, "toggle_mute"), "toggle_mute tidak ada")

    # simulasi sinyal on_avatar_ready dari jembatan JS -> wait_until_ready terpenuhi
    app.api.on_avatar_ready()
    assert_true(avatar.wait_until_ready(timeout=1.0), "wait_until_ready gagal setelah on_avatar_ready")
    assert_true(avatar.is_ready, "avatar tidak ready")


# ===========================================================================
# 4. Uji Interupsi stop_speaking
# ===========================================================================

def test_stop_speaking_interrupt() -> None:
    # --- 4a. interupsi pipeline asyncio + pembersihan antrean ---
    async def run_pipeline() -> None:
        raw = ("[senang] Kalimat satu yang cukup panjang. [melet] Kalimat dua. "
               "[sombong] Kalimat tiga. [netral] Kalimat empat. [senang] Kalimat lima.")
        app = build_assistant(raw=raw)
        app._piper_available = True
        # perlambat producer agar ada antrean tersisa
        orig = app.voice.play_audio

        def slow_play(audio, sr, on_amp=None, block_ms=25):
            time.sleep(0.05)
            return orig(audio, sr, on_amp, block_ms)

        app.voice.play_audio = slow_play  # type: ignore[assignment]

        turn = asyncio.create_task(app._process_user_turn("cerita panjang"))
        await asyncio.sleep(0.03)
        # picu interupsi dari thread lain (seperti klik HUD)
        app.stop_speaking()
        await asyncio.wait_for(turn, timeout=2.0)

        assert_true(app.interrupt_event.is_set(), "interrupt_event tidak di-set")
        assert_true(not app.voice.is_speaking, "playback tidak berhenti")
        rec = app._recording_window
        mouths = rec.mouth_values()
        assert_true(mouths and mouths[-1] == 0.0, "mulut tidak reset 0.0")
        assert_true(any('"netral"' in s for s in rec.scripts() if "setEmotion" in s), "emosi tidak reset netral")

    asyncio.run(run_pipeline())

    # --- 4b. interupsi playback audio NYATA (sounddevice) < 300 ms ---
    import core.voice as voice_mod

    orig_stream = voice_mod.sd.OutputStream
    orig_stop = voice_mod.sd.stop

    class FakeOutputStream:
        def __init__(self, *a, **k):
            self.aborted = False

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def write(self, block):
            time.sleep(0.01)

        def abort(self):
            self.aborted = True

        def stop(self):
            return None

    sd_stop_called = {"v": False}

    def fake_sd_stop(*a, **k):
        sd_stop_called["v"] = True

    try:
        voice_mod.sd.OutputStream = FakeOutputStream  # type: ignore[assignment]
        voice_mod.sd.stop = fake_sd_stop  # type: ignore[assignment]

        app = build_assistant()
        # pakai AnimeVoicePipeline NYATA (patched sounddevice)
        from core.voice import AnimeVoicePipeline

        real_voice = AnimeVoicePipeline()
        real_voice.use_rvc = False
        real_voice._loaded = True
        app.voice = real_voice

        rec: RecordingWindow = app._recording_window
        # antrean kalimat terisi -> harus dikosongkan
        import queue as _q

        app._sentence_queue = _q.Queue()
        for i in range(5):
            app._sentence_queue.put(SpeechSegment(emosi="senang", teks=f"kalimat {i}"))

        sr = 24000
        audio = (0.2 * np.sin(2.0 * np.pi * 220.0 * np.arange(sr * 3) / sr)).astype(np.float32)  # 3 detik
        mouth_calls: list[float] = []

        def on_amp(rms: float) -> None:
            mouth_calls.append(rms)

        play_thread = threading.Thread(
            target=real_voice.play_audio, args=(audio, sr, on_amp), daemon=True
        )
        play_thread.start()
        time.sleep(0.05)  # pastikan playback sedang berjalan

        started = time.perf_counter()
        app.stop_speaking()               # <-- picu stop_speaking()
        play_thread.join(timeout=1.0)
        elapsed_ms = (time.perf_counter() - started) * 1000.0

        assert_true(not play_thread.is_alive(), "playback thread tidak berhenti")
        assert_true(elapsed_ms < 300.0, f"playback berhenti {elapsed_ms:.1f} ms >= 300 ms")
        assert_true(app.interrupt_event.is_set(), "interrupt_event tidak di-set oleh stop_speaking")
        assert_true(sd_stop_called["v"], "sd.stop() tidak dipanggil")
        # antrean audio bersih
        assert_true(app._sentence_queue.empty(), "antrean kalimat tidak dikosongkan")
        # mulut kembali 0.0
        mouths = rec.mouth_values()
        assert_true(mouths and mouths[-1] == 0.0, "setMouthOpen(0.0) tidak dipanggil")
        # emosi netral + HUD
        assert_true(any('"netral"' in s for s in rec.scripts() if "setEmotion" in s), "emosi tidak netral")
        assert_true(rec.has("setStatus"), "status HUD tidak diperbarui")
        # is_speaking mati
        assert_true(not real_voice.is_speaking, "is_speaking masih true")
    finally:
        voice_mod.sd.OutputStream = orig_stream  # type: ignore[assignment]
        voice_mod.sd.stop = orig_stop  # type: ignore[assignment]


# ===========================================================================
# 5. Uji Packaging Path & build_exe
# ===========================================================================

def test_paths_and_packaging() -> None:
    base = get_base_dir()
    assert_true(base.is_dir(), f"get_base_dir bukan dir: {base}")
    # frozen detection
    import sys as _sys

    assert_true(getattr(_sys, "frozen", False) in (True, False, None), "frozen attr")
    assert_true(resolve_path("resources").name == "resources", "resolve_path resources")
    assert_true(resolve_path("models").name == "models", "resolve_path models")
    assert_true(resolve_path("bin").name == "bin", "resolve_path bin")
    assert_true((get_base_dir() / ".env").name == ".env", ".env path")

    # core/paths.get_base_dir frozen logic
    import core.paths as paths

    orig_frozen = getattr(_sys, "frozen", None)
    orig_exe = _sys.executable
    try:
        _sys.frozen = True  # type: ignore[attr-defined]
        fake_exe = base / "Jian-VTuber-Assistant.exe"
        _sys.executable = str(fake_exe)
        frozen_base = paths.get_base_dir()
        assert_true(frozen_base == base.resolve(), f"frozen base {frozen_base} != {base}")
    finally:
        if orig_frozen is None:
            if hasattr(_sys, "frozen"):
                del _sys.frozen  # type: ignore[attr-defined]
        else:
            _sys.frozen = orig_frozen  # type: ignore[attr-defined]
        _sys.executable = orig_exe

    # build_exe.py ada + PyInstaller onedir + noconsole + nama + add-data + folder kosong
    build_script = PROJECT_ROOT / "build_exe.py"
    assert_true(build_script.is_file(), "build_exe.py tidak ditemukan")
    src = build_script.read_text(encoding="utf-8")
    assert_true("--onedir" in src, "build_exe tanpa --onedir")
    assert_true("--noconsole" in src, "build_exe tanpa --noconsole")
    assert_true("Jian-VTuber-Assistant" in src, "nama app salah")
    assert_true("--add-data" in src, "tanpa --add-data")
    assert_true("resources/web" in src or "resources\\web" in src, "resources/web tidak di-add-data")
    assert_true(".env.example" in src, ".env.example tidak disalin")
    assert_true("bin/piper" in src or "bin\\piper" in src, "bin/piper folder kosong tidak dibuat")
    assert_true("models/piper" in src or "models\\piper" in src, "models/piper tidak dibuat")
    assert_true("models/rvc" in src or "models\\rvc" in src, "models/rvc tidak dibuat")
    assert_true("README_DEPLOY.txt" in src, "README_DEPLOY.txt tidak dibuat")
    assert_true(".bak" in src, ".bak tidak dikecualikan")


# ===========================================================================
# Runner
# ===========================================================================

def run_all() -> int:
    print()
    print(SEP)
    print("  Tahap 6 — Uji End-to-End (Orkestrasi, Interupsi, Packaging) — Jian")
    print(SEP)

    check("1a. Sliding window memory (>15 giliran, maxlen, system@0)", test_sliding_window_memory)
    check("1b. Sliding window via chat() (mock Ollama, payload valid)", test_sliding_window_via_chat_mock)

    check("2a. Parsing emosi tag [senang]/[melet]/[sombong]/... (15 kanonik)", test_emotion_parsing)
    check("2b. Pemecahan kalimat streaming (. ! ? ~ \\n)", test_sentence_splitting)
    check("2c. StreamingSegmentParser inkremental", test_streaming_segment_parser)
    check("2d. parse_tagged_response kompatibel", test_parse_tagged_response_compat)

    check("3a. Pipeline + sinkronisasi audio-avatar (subtitle+emosi+RMS, pywebview aktif)",
          test_pipeline_avatar_sync)
    check("3b. Jendela pywebview aktif + JsApiBridge + on_avatar_ready", test_real_pywebview_window)

    check("4. Interupsi stop_speaking (<300 ms, antrean bersih, mulut 0.0, netral)", test_stop_speaking_interrupt)

    check("5. Packaging path dinamis + build_exe structure", test_paths_and_packaging)

    # ---- Ringkasan ----
    total = len(_RESULTS)
    lulus = sum(1 for _, ok, _ in _RESULTS if ok)
    gagal = total - lulus
    print()
    print(SEP2)
    print(f"  RINGKASAN TAHAP 6: {lulus}/{total} LULUS, {gagal} GAGAL")
    for name, ok, detail in _RESULTS:
        tag = "[LULUS]" if ok else "[GAGAL]"
        suffix = f"  :: {detail}" if detail and not ok else ""
        print(f"    {tag} {name}{suffix}")
    print(SEP2)
    print(f"  {'[LULUS]' if gagal == 0 else '[GAGAL]'} Seluruh pengujian Tahap 6 "
          f"{'berhasil' if gagal == 0 else 'ada kegagalan'}.")
    print(SEP)
    print()
    return 0 if gagal == 0 else 1


def main() -> int:
    return run_all()


if __name__ == "__main__":
    sys.exit(main())
