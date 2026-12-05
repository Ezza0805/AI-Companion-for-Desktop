"""
tests/test_bilingual_pipeline.py — Uji Pipeline Bilingual (STT ID -> LLM & TTS JP Jane Doe)
========================================================================================
Memvalidasi seluruh perubahan pipeline bilingual tanpa memerlukan server Ollama,
GPT-SoVITS, VOICEVOX, maupun mikrofon aktif (menggunakan mock/stub terstruktur).

Jalankan:
    python tests/test_bilingual_pipeline.py
"""

from __future__ import annotations

import asyncio
import io
import json
import os
import sys
import tempfile
import threading
import time
import traceback
import wave
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable
from unittest.mock import patch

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
    tag = "[LULUS]" if ok else "[GAGAL]"
    suffix = f"  :: {detail}" if detail else ""
    print(f"  {tag} {name}{suffix}", flush=True)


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


@contextmanager
def _temp_env(**overrides: str | None):
    saved = {k: os.environ.get(k) for k in overrides}
    try:
        for k, v in overrides.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        yield
    finally:
        for k, prev in saved.items():
            if prev is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = prev


def _make_pcm16_wav_bytes(
    sample_rate: int = 32000,
    duration_sec: float = 0.2,
    channels: int = 1,
    freq_hz: float = 440.0,
) -> bytes:
    n_samples = int(sample_rate * duration_sec)
    t = np.linspace(0.0, duration_sec, n_samples, endpoint=False)
    mono = (0.25 * np.sin(2.0 * np.pi * freq_hz * t) * 32767.0).astype(np.int16)
    if channels > 1:
        frames = np.repeat(mono[:, None], channels, axis=1).reshape(-1)
    else:
        frames = mono
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(frames.tobytes())
    return buf.getvalue()


# ===========================================================================
# 1. core/llm.py — Modelfile SYSTEM, JP punctuation, sanitization, prefixes
# ===========================================================================

def test_llm_modelfile_system_behavior() -> None:
    from core.llm import JIAN_SYSTEM_PROMPT, CharacterBrain

    assert_true(JIAN_SYSTEM_PROMPT == "", f"JIAN_SYSTEM_PROMPT harus kosong, dapat {JIAN_SYSTEM_PROMPT!r}")

    with _temp_env(USE_MODELFILE_SYSTEM=None, JIAN_SYSTEM_PROMPT=None):
        brain_default = CharacterBrain()
        assert_true(brain_default.use_modelfile_system is True, "default USE_MODELFILE_SYSTEM harus True")
        assert_true(brain_default.system_prompt == "", "default system_prompt harus ''")
        msgs = brain_default.build_messages("Halo Jane!")
        assert_true(
            not any(m["role"] == "system" and "Jian" in m["content"] for m in msgs),
            f"System prompt ID tidak boleh menimpa Modelfile: {msgs}",
        )
        assert_true(msgs[-1] == {"role": "user", "content": "Halo Jane!"}, "user message terakhir salah")

    # Even if JIAN_SYSTEM_PROMPT is non-empty, USE_MODELFILE_SYSTEM=true preserves Modelfile SYSTEM
    with _temp_env(USE_MODELFILE_SYSTEM="true", JIAN_SYSTEM_PROMPT="Prompt override"):
        brain_mf = CharacterBrain()
        msgs_mf = brain_mf.build_messages("Tes")
        assert_true(
            not any(m["content"] == "Prompt override" for m in msgs_mf),
            "USE_MODELFILE_SYSTEM=true tidak boleh menyisipkan custom system prompt",
        )

    # USE_MODELFILE_SYSTEM=false + empty JIAN_SYSTEM_PROMPT="" -> tetap kosong (tidak dipaksa ID)
    with _temp_env(USE_MODELFILE_SYSTEM="false", JIAN_SYSTEM_PROMPT=""):
        brain_empty = CharacterBrain()
        assert_true(brain_empty.use_modelfile_system is False, "use_modelfile_system harus False")
        assert_true(brain_empty.system_prompt == "", "JIAN_SYSTEM_PROMPT='' tidak boleh dipaksa ke ID")
        msgs_empty = brain_empty.build_messages("Tes")
        assert_true(
            not any(m["role"] == "system" and "Jian" in m["content"] for m in msgs_empty),
            "Empty JIAN_SYSTEM_PROMPT tidak boleh diisi paksa",
        )

    # USE_MODELFILE_SYSTEM=false + JIAN_SYSTEM_PROMPT diisi -> sisipkan di indeks 0 + pertahankan memory & history
    with _temp_env(USE_MODELFILE_SYSTEM="false", JIAN_SYSTEM_PROMPT="Persona khusus"):
        from core.memory import CompanionMemory

        brain_custom = CharacterBrain()
        tmp = tempfile.mkdtemp(prefix="jane_llm_mem_")
        brain_custom.memory = CompanionMemory(db_path=Path(tmp) / "m.db", enabled=True)
        brain_custom.memory.add_or_update_memory("name", "Ezza")
        brain_custom._append_history("Hai", "[sapa] やあ。")
        msgs_custom = brain_custom.build_messages("Apa hobiku?")
        assert_true(msgs_custom[0] == {"role": "system", "content": "Persona khusus"}, "custom system bukan @0")
        assert_true(
            any(m["role"] == "system" and "Ezza" in m["content"] for m in msgs_custom),
            "memory message tidak dipertahankan",
        )
        assert_true(
            any(m["role"] == "assistant" and "やあ。" in m["content"] for m in msgs_custom),
            "history sliding window tidak dipertahankan",
        )


def test_llm_japanese_punctuation_and_cleaning() -> None:
    from core.llm import (
        SENTENCE_ENDINGS,
        StreamingSegmentParser,
        parse_tagged_response,
        sanitize_for_tts,
        split_sentences,
    )

    for punct in ("。", "！", "？"):
        assert_true(punct in SENTENCE_ENDINGS, f"{punct} tidak ada di SENTENCE_ENDINGS")

    # split_sentences dengan tanda baca Jepang
    jp_parts = split_sentences("[sapa] やあ、お疲れ様。 [senang] 今日はいい天気だね！ [pikir] 何か隠し事してる？")
    assert_true(
        jp_parts == ["やあ、お疲れ様。", "今日はいい天気だね！", "何か隠し事してる？"],
        f"split_sentences JP salah: {jp_parts}",
    )

    # StreamingSegmentParser incremental per kalimat Jepang
    parser = StreamingSegmentParser()
    tokens = [
        "[sa", "pa] やあ、", "お疲れ様。",
        " [sen", "ang] 隠", "し事なら、私にはお見通しよ！",
        " [me", "let] そうでしょ？",
    ]
    emitted = []
    for i, tok in enumerate(tokens):
        out = parser.feed(tok)
        emitted.extend(out)
        if i == 2:
            assert_true(len(emitted) == 1 and emitted[0].teks == "やあ、お疲れ様。", f"early JP emit gagal: {emitted}")
            assert_true(emitted[0].emosi == "sapa", f"emosi sapa salah: {emitted[0].emosi}")
    emitted.extend(parser.flush())
    assert_true(len(emitted) == 3, f"jumlah segmen streaming JP salah: {emitted}")
    assert_true([s.emosi for s in emitted] == ["sapa", "senang", "melet"], f"emosi streaming: {emitted}")
    assert_true(
        [s.teks for s in emitted] == [
            "やあ、お疲れ様。",
            "隠し事なら、私にはお見通しよ！",
            "そうでしょ？",
        ],
        f"teks streaming: {emitted}",
    )

    # sanitize_for_tts hapus （...）, (...), *...*
    cleaned = sanitize_for_tts("*tersenyum* （微笑みながら） やあ、お疲れ様。(wink) **テスト**")
    assert_true(cleaned == "やあ、お疲れ様。 テスト", f"sanitize_for_tts gagal: {cleaned!r}")

    # parse_tagged_response hapus prefiks Jian:, Jane:, Jane Doe: dengan ':' maupun '：'
    for prefix in ("Jian:", "Jane:", "Jane Doe:", "Jian：", "Jane：", "Jane Doe："):
        resp = parse_tagged_response(f"{prefix} [sapa] やあ、元気？（笑）")
        assert_true(resp.emosi == "sapa", f"emosi prefix {prefix}: {resp}")
        assert_true(resp.jawaban == "やあ、元気？", f"prefix {prefix} bocor: {resp.jawaban!r}")


# ===========================================================================
# 2. core/voice.py — GPT-SoVITS, VOICEVOX, is_ready, skip RVC, playback/stop
# ===========================================================================

def test_voice_engine_selection_and_is_ready() -> None:
    from core.voice import AnimeVoicePipeline

    with _temp_env(TTS_ENGINE=None):
        v = AnimeVoicePipeline()
        assert_true(v.tts_engine == "gpt-sovits", f"default tts_engine harus gpt-sovits: {v.tts_engine}")
        assert_true(v.is_ready is True, "gpt-sovits harus is_ready=True")

    with _temp_env(TTS_ENGINE="voicevox"):
        v_vv = AnimeVoicePipeline()
        assert_true(v_vv.tts_engine == "voicevox", f"voicevox tts_engine: {v_vv.tts_engine}")
        assert_true(v_vv.is_ready is True, "voicevox harus is_ready=True")

    with _temp_env(TTS_ENGINE="piper", PIPER_EXE_PATH="nonexistent_piper.exe", PIPER_MODEL_PATH="nonexistent.onnx"):
        v_p = AnimeVoicePipeline()
        assert_true(v_p.tts_engine == "piper", f"piper tts_engine: {v_p.tts_engine}")
        assert_true(v_p.is_ready is False, "piper tanpa file harus is_ready=False")

        tmp = Path(tempfile.mkdtemp(prefix="piper_dummy_"))
        exe = tmp / "piper.exe"
        onnx = tmp / "model.onnx"
        exe.write_bytes(b"")
        onnx.write_bytes(b"")
        v_p.piper_exe_path = exe
        v_p.piper_model_path = onnx
        assert_true(v_p.is_ready is True, "piper dengan file lengkap harus is_ready=True")


def test_voice_gpt_sovits_in_memory_and_skip_rvc() -> None:
    from core.voice import AnimeVoicePipeline

    wav_stereo = _make_pcm16_wav_bytes(sample_rate=32000, duration_sec=0.15, channels=2)
    captured: dict[str, Any] = {}

    class _FakeResp:
        def __init__(self, data: bytes) -> None:
            self._data = data

        def __enter__(self) -> "_FakeResp":
            return self

        def __exit__(self, *a: Any) -> bool:
            return False

        def read(self) -> bytes:
            return self._data

    def fake_urlopen(req, timeout=None):
        captured["url"] = req.full_url
        captured["method"] = req.get_method()
        captured["headers"] = {k.lower(): v for k, v in req.header_items()}
        captured["payload"] = json.loads(req.data.decode("utf-8"))
        captured["timeout"] = timeout
        return _FakeResp(wav_stereo)

    with _temp_env(
        TTS_ENGINE="gpt-sovits",
        GPT_SOVITS_URL="http://127.0.0.1:9880",
        GPT_SOVITS_REF_AUDIO="models/gpt_sovits/jane_doe_ref.wav",
        GPT_SOVITS_REF_TEXT="ふふっ、そんな顔をしてどうしたの？",
        GPT_SOVITS_REF_LANG="ja",
        GPT_SOVITS_TEXT_LANG="ja",
        GPT_SOVITS_SPEED="0.95",
        USE_RVC="true",
    ):
        voice = AnimeVoicePipeline()
        # Simulasikan RVC aktif untuk memastikan GPT-SoVITS tetap melewati RVC
        voice.use_rvc = True
        voice._rvc_ready = True
        rvc_called = {"v": False}

        def fail_if_rvc_called(*a: Any, **k: Any):
            rvc_called["v"] = True
            raise AssertionError("RVC tidak boleh dipanggil saat tts_engine == 'gpt-sovits'")

        voice._convert_rvc_onnx = fail_if_rvc_called  # type: ignore[assignment]
        voice.load()

        with patch("urllib.request.urlopen", side_effect=fake_urlopen):
            audio, sr, metrics = voice.synthesize("  やあ、お疲れ様。  ")

        assert_true(not rvc_called["v"], "RVC dipanggil padahal gpt-sovits")
        assert_true(captured["url"] == "http://127.0.0.1:9880/tts", f"URL salah: {captured['url']}")
        assert_true(captured["method"] == "POST", f"method salah: {captured['method']}")
        payload = captured["payload"]
        assert_true(payload["text"] == "やあ、お疲れ様。", f"text salah: {payload['text']!r}")
        assert_true(payload["text_lang"] == "ja", f"text_lang salah: {payload['text_lang']}")
        assert_true(Path(payload["ref_audio_path"]).is_absolute(), f"ref_audio_path harus absolut: {payload['ref_audio_path']}")
        assert_true(
            payload["ref_audio_path"].endswith(str(Path("models/gpt_sovits/jane_doe_ref.wav"))),
            f"ref_audio_path salah: {payload['ref_audio_path']}",
        )
        assert_true(payload["prompt_text"] == "ふふっ、そんな顔をしてどうしたの？", "prompt_text salah")
        assert_true(payload["prompt_lang"] == "ja", "prompt_lang salah")
        assert_true(payload["text_split_method"] == "cut0", "text_split_method salah")
        assert_true(abs(payload["speed_factor"] - 0.95) < 1e-6, "speed_factor salah")
        assert_true(payload["media_type"] == "wav", "media_type salah")
        assert_true(payload["streaming_mode"] is False, "streaming_mode harus False")

        assert_true(sr == 32000, f"sample_rate salah: {sr}")
        assert_true(audio.dtype == np.float32 and audio.ndim == 1, f"audio harus float32 mono: {audio.dtype}, {audio.shape}")
        assert_true(len(audio) == int(32000 * 0.15), f"panjang audio mono salah: {len(audio)}")
        assert_true(metrics.used_rvc is False and metrics.rvc_ms == 0.0, "metrics RVC harus nonaktif")
        assert_true(metrics.sample_rate == 32000 and metrics.audio_duration_sec > 0.1, "metrics durasi salah")

        # Pastikan play_audio() + stop() kompatibel dengan output GPT-SoVITS
        import core.voice as voice_mod

        class _FakeOutStream:
            def __init__(self, *a: Any, **k: Any) -> None:
                self.aborted = False

            def __enter__(self) -> "_FakeOutStream":
                return self

            def __exit__(self, *a: Any) -> bool:
                return False

            def write(self, block: Any) -> None:
                time.sleep(0.01)

            def abort(self) -> None:
                self.aborted = True

        rms_values: list[float] = []
        with patch.object(voice_mod.sd, "OutputStream", _FakeOutStream), patch.object(voice_mod.sd, "stop"):
            long_audio = np.tile(audio, 10)  # ~1.5s
            t_play = threading.Thread(
                target=voice.play_audio,
                args=(long_audio, sr, rms_values.append),
                daemon=True,
            )
            t_play.start()
            time.sleep(0.03)
            voice.stop()
            t_play.join(timeout=1.0)
        assert_true(not t_play.is_alive(), "play_audio tidak berhenti setelah stop()")
        assert_true(any(r > 0.0 for r in rms_values) and rms_values[-1] == 0.0, f"RMS lip-sync salah: {rms_values}")


def test_voice_voicevox_and_rvc_forward() -> None:
    from core.voice import AnimeVoicePipeline

    wav_vv = _make_pcm16_wav_bytes(sample_rate=24000, duration_sec=0.1, channels=1)
    calls: list[dict[str, Any]] = []

    class _FakeResp:
        def __init__(self, data: bytes) -> None:
            self._data = data

        def __enter__(self) -> "_FakeResp":
            return self

        def __exit__(self, *a: Any) -> bool:
            return False

        def read(self) -> bytes:
            return self._data

    def fake_urlopen(req, timeout=None):
        calls.append({"url": req.full_url, "data": req.data})
        if "/audio_query" in req.full_url:
            return _FakeResp(json.dumps({"accent_phrases": [], "speedScale": 1.0, "intonationScale": 1.0}).encode("utf-8"))
        if "/synthesis" in req.full_url:
            return _FakeResp(wav_vv)
        raise AssertionError(f"Unexpected URL: {req.full_url}")

    with _temp_env(
        TTS_ENGINE="voicevox",
        VOICEVOX_URL="http://127.0.0.1:50021",
        VOICEVOX_SPEAKER="8",
        VOICEVOX_SPEED="1.1",
        VOICEVOX_INTONATION="1.2",
        RVC_PITCH_SHIFT="0.0",
        USE_RVC="true",
    ):
        voice = AnimeVoicePipeline()
        voice._loaded = True
        voice.use_rvc = True
        voice._rvc_ready = True
        voice._active_provider = "CUDAExecutionProvider"
        rvc_args: dict[str, Any] = {}

        def fake_rvc(audio_f32: np.ndarray, src_sr: int):
            rvc_args["len"] = len(audio_f32)
            rvc_args["src_sr"] = src_sr
            rvc_args["pitch_shift"] = voice.pitch_shift
            return audio_f32 * 0.5, 40000

        voice._convert_rvc_onnx = fake_rvc  # type: ignore[assignment]

        with patch("urllib.request.urlopen", side_effect=fake_urlopen):
            audio, sr, metrics = voice.synthesize("こんにちは")

        assert_true(len(calls) == 2, f"harus memanggil audio_query + synthesis: {len(calls)}")
        assert_true("/audio_query?" in calls[0]["url"] and "speaker=8" in calls[0]["url"], f"query url: {calls[0]['url']}")
        synth_payload = json.loads(calls[1]["data"].decode("utf-8"))
        assert_true(abs(synth_payload["speedScale"] - 1.1) < 1e-6, "speedScale salah")
        assert_true(abs(synth_payload["intonationScale"] - 1.2) < 1e-6, "intonationScale salah")
        assert_true(rvc_args["src_sr"] == 24000 and rvc_args["pitch_shift"] == 0.0, f"RVC forward salah: {rvc_args}")
        assert_true(sr == 40000 and metrics.used_rvc is True, f"metrics RVC VOICEVOX salah: {metrics}")
        assert_true(audio.dtype == np.float32 and len(audio) > 0, "output audio kosong")


# ===========================================================================
# 3. main.py — voice.is_ready, STT_LANGUAGE, chat_stream(language="ja")
# ===========================================================================

def test_main_bilingual_wiring() -> None:
    import main as main_mod
    from core.avatar import AvatarController
    from core.llm import StreamingSegmentParser
    from core.voice import AnimeVoicePipeline, SynthesisMetrics

    async def run() -> None:
        # 3a. _initialize_components memakai self.voice.is_ready
        with _temp_env(TTS_ENGINE="gpt-sovits", PIPER_EXE_PATH="missing.exe", PIPER_MODEL_PATH="missing.onnx"):
            app = main_mod.VTuberAssistant.__new__(main_mod.VTuberAssistant)
            app.text_only = True
            app.avatar = AvatarController()
            app.voice = AnimeVoicePipeline()
            app.ear = None
            app._piper_available = False

            class _PingBrain:
                base_url = "http://127.0.0.1:11434"
                model = "jane-doe-jp"

                async def ping(self) -> bool:
                    return True

            app.brain = _PingBrain()
            ok = await app._initialize_components()
            assert_true(ok is True, "_initialize_components gagal")
            assert_true(app._piper_available is True, "_piper_available harus True untuk gpt-sovits via is_ready")

        # 3b. _get_user_input meneruskan STT_LANGUAGE dari .env ke ear.listen(...)
        listen_calls: list[tuple[Any, ...]] = []

        class _FakeEar:
            def listen(self, language, beam_size, stop_event, on_speech_start):
                listen_calls.append((language, beam_size, stop_event, on_speech_start))
                return "halo jane doe"

        app2 = main_mod.VTuberAssistant.__new__(main_mod.VTuberAssistant)
        app2.text_only = False
        app2.avatar = AvatarController()
        app2.ear = _FakeEar()
        app2._muted_event = threading.Event()
        app2._app_stop_event = threading.Event()
        app2._listen_stop_event = threading.Event()
        app2.ptt_mode = False
        app2._ptt_active = threading.Event()

        with _temp_env(STT_LANGUAGE="id"):
            got = await app2._get_user_input()
        assert_true(got == "halo jane doe", f"STT text salah: {got!r}")
        assert_true(len(listen_calls) == 1 and listen_calls[0][0] == "id", f"STT language salah: {listen_calls}")

        # 3c. _process_user_turn meneruskan language="ja" ke brain.chat_stream
        chat_lang_calls: list[str] = []

        class _JPBrain:
            async def chat_stream(self, user_text: str, language: str = "id", images=None):
                chat_lang_calls.append(language)
                p = StreamingSegmentParser()
                for seg in p.feed("[sapa] やあ、元気？"):
                    yield seg
                for seg in p.flush():
                    yield seg

        class _RecordingVoice:
            def synthesize(self, text: str):
                sr = 32000
                audio = (0.2 * np.sin(2.0 * np.pi * 220.0 * np.arange(1600) / sr)).astype(np.float32)
                return audio, sr, SynthesisMetrics(sample_rate=sr, audio_duration_sec=0.05)

            def play_audio(self, audio, sr, on_amplitude=None, block_ms=25):
                if on_amplitude:
                    on_amplitude(0.15)
                    on_amplitude(0.0)

            def stop(self):
                return None

        app3 = main_mod.VTuberAssistant.__new__(main_mod.VTuberAssistant)
        app3.avatar = AvatarController()
        app3.brain = _JPBrain()
        app3.voice = _RecordingVoice()
        app3._app_stop_event = threading.Event()
        app3._listen_stop_event = threading.Event()
        app3._muted_event = threading.Event()
        app3.interrupt_event = threading.Event()
        app3._sentence_queue = None
        app3._producer_task = None
        app3._consumer_task = None
        app3._loop = None
        app3._speaking_flag = threading.Event()
        app3._piper_available = True
        app3._warned_no_piper = True
        app3._barge_in = None
        app3.enable_vision = False

        await app3._process_user_turn("Halo Jane!")
        assert_true(chat_lang_calls == ["ja"], f"chat_stream harus dipanggil dengan language='ja': {chat_lang_calls}")

    asyncio.run(run())


# ===========================================================================
# 4. index.html, .env.example, .gitignore
# ===========================================================================

def test_ui_env_and_gitignore_bilingual() -> None:
    html = (PROJECT_ROOT / "resources" / "web" / "index.html").read_text(encoding="utf-8")
    for font in ('"Yu Gothic UI"', '"Meiryo"', '"Noto Sans JP"'):
        assert_true(font in html, f"Font Jepang {font} tidak ada di resources/web/index.html")

    env_ex = (PROJECT_ROOT / ".env.example").read_text(encoding="utf-8")
    expected_env_lines = [
        "STT_LANGUAGE=id",
        "OLLAMA_MODEL=jane-doe-jp",
        "USE_MODELFILE_SYSTEM=true",
        "TTS_ENGINE=gpt-sovits",
        "GPT_SOVITS_URL=http://127.0.0.1:9880",
        "GPT_SOVITS_REF_AUDIO=models/gpt_sovits/jane_doe_ref.wav",
        "GPT_SOVITS_REF_TEXT=ふふっ、そんな顔をしてどうしたの？ 隠し事なら、私にはお見通しよ。",
        "GPT_SOVITS_REF_LANG=ja",
        "GPT_SOVITS_TEXT_LANG=ja",
        "GPT_SOVITS_SPEED=0.95",
    ]
    for line in expected_env_lines:
        assert_true(line in env_ex, f".env.example kekurangan: {line}")

    gi = (PROJECT_ROOT / ".gitignore").read_text(encoding="utf-8")
    assert_true("models/gpt_sovits/*" in gi, ".gitignore tidak mengabaikan models/gpt_sovits/*")
    assert_true("!models/gpt_sovits/.gitkeep" in gi, ".gitignore tidak melacak models/gpt_sovits/.gitkeep")
    assert_true("*.ckpt" in gi and "*.wav" in gi, ".gitignore tidak mengabaikan *.ckpt / *.wav")


# ===========================================================================
# Runner
# ===========================================================================

def run_all() -> int:
    print()
    print(SEP)
    print("  Uji Pipeline Bilingual — Input ID -> Output LLM & TTS JP (Jane Doe)")
    print(SEP)

    check("1a. CharacterBrain USE_MODELFILE_SYSTEM=true & JIAN_SYSTEM_PROMPT=''", test_llm_modelfile_system_behavior)
    check("1b. Tanda baca JP (。！？), sanitasi （...）, prefiks Jane Doe:", test_llm_japanese_punctuation_and_cleaning)
    check("2a. AnimeVoicePipeline tts_engine & is_ready", test_voice_engine_selection_and_is_ready)
    check("2b. _synthesize_gpt_sovits in-memory WAV & lewati RVC otomatis", test_voice_gpt_sovits_in_memory_and_skip_rvc)
    check("2c. _synthesize_voicevox + teruskan ke _convert_rvc_onnx", test_voice_voicevox_and_rvc_forward)
    check("3. main.py is_ready, STT_LANGUAGE, chat_stream(language='ja')", test_main_bilingual_wiring)
    check("4. Font JP index.html, .env.example, dan .gitignore", test_ui_env_and_gitignore_bilingual)

    total = len(_RESULTS)
    lulus = sum(1 for _, ok, _ in _RESULTS if ok)
    gagal = total - lulus
    print()
    print(SEP2)
    print(f"  RINGKASAN BILINGUAL: {lulus}/{total} LULUS, {gagal} GAGAL")
    print(SEP2)
    return 0 if gagal == 0 else 1


if __name__ == "__main__":
    sys.exit(run_all())
