"""
tests/test_character_profiles.py — Profil Karakter Terpadu (Live2D + Ekspresi + TTS)
===================================================================================
Memvalidasi bahwa `config/character_profiles.json` + `core/character_profiles.py`
mengikat model Live2D, mode ekspresi, dan preset TTS secara konsisten untuk
`jane-doe` (default) dan `midori`.

Jalankan:
    python -m pytest tests/test_character_profiles.py -q
"""

from __future__ import annotations

from pathlib import Path

from core.character_profiles import (
    default_profile_id,
    get_profile,
    list_public_profiles,
    load_character_profiles,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CANONICAL_EMOTIONS = {
    "netral", "senang", "malu", "cinta", "sapa", "pikir", "sombong", "melet",
    "cemberut", "kesal", "marah", "suram", "nangis", "kaget", "mimisan",
}
PARAMETER_BLEND_KEYS = {
    "ParamMouthForm", "ParamEyeLSmile", "ParamEyeRSmile", "ParamBrowLY",
    "ParamBrowRY", "ParamBrowLAngle", "ParamBrowRAngle", "ParamCheek",
}


def test_only_two_profiles_and_jane_is_default() -> None:
    profiles = load_character_profiles(force=True)
    assert set(profiles) == {"jane-doe", "midori"}
    assert default_profile_id(profiles) == "jane-doe"


def test_jane_detects_model_in_jane_doe_folder() -> None:
    profile = get_profile("jane-doe")
    path = profile.model_path()
    assert path is not None, "Jane Doe .model3.json harus terdeteksi"
    assert path.name == "jian.model3.json"
    assert path.parent.name == "Jane-Doe"
    assert path.is_file()
    assert profile.expression_mode == "model_expressions"
    assert profile.model_server_url().startswith("/web/models/Jane-Doe/")
    assert profile.model_web_relative_url() == "./models/Jane-Doe/jian.model3.json"


def test_jane_maps_canonical_emotion_tags() -> None:
    profile = get_profile("jane-doe")
    assert set(profile.expressions) == CANONICAL_EMOTIONS


def test_midori_uses_parameter_blend_without_breaking_lipsync() -> None:
    profile = get_profile("midori")
    assert profile.expression_mode == "parameter_blend"
    assert set(profile.parameter_blend) == CANONICAL_EMOTIONS
    for emotion, params in profile.parameter_blend.items():
        assert PARAMETER_BLEND_KEYS.issubset(params), emotion
        # Lip-sync memakai ParamMouthOpenY; parameter ini tidak boleh ditimpa.
        assert "ParamMouthOpenY" not in params
    assert profile.model_web_relative_url().endswith("/midori/midori.model3.json")
    assert profile.model_server_url() == "/web/models/midori/midori.model3.json"


def test_profiles_expose_synced_tts_and_model_payload() -> None:
    public = {item["id"]: item for item in list_public_profiles()}
    assert set(public) == {"jane-doe", "midori"}
    for item in public.values():
        assert item["tts_engine"] == "gpt-sovits"
        assert item["expression_mode"] in ("model_expressions", "parameter_blend")
        assert item["model_url"].startswith("./models/")
        assert item["character_name"]
        assert item["greeting"]
        assert set(item["framing"]) >= {
            "scale_multiplier", "offset_x", "offset_y"
        }
        assert float(item["framing"]["scale_multiplier"]) > 0
    assert public["midori"]["model_url"] == "./models/midori/midori.model3.json"


def test_profiles_store_character_persona_and_greeting() -> None:
    jane = get_profile("jane-doe")
    midori = get_profile("midori")

    for profile, name in ((jane, "Jane"), (midori, "Midori")):
        prompt = profile.system_prompt
        assert prompt, f"system_prompt {profile.profile_id} kosong"
        assert "||" in prompt, "format bilingual `||` wajib ada di persona"
        for tag in CANONICAL_EMOTIONS:
            assert f"[{tag}]" in prompt, f"tag [{tag}] hilang dari persona"
        assert name in profile.greeting, f"greeting harus menyebut {name}"

    assert jane.greeting.startswith("Halo! Aku Jane")
    assert midori.greeting.startswith("Halo! Aku Midori")


def test_apply_character_persona_updates_brain_prompts() -> None:
    from core.llm import CharacterBrain

    brain = CharacterBrain()
    # Riwayat Jane lama tidak boleh bocor ke persona Midori.
    brain.chat_history.append({"role": "assistant", "content": "[sapa] Jane lama"})
    profile = get_profile("midori")
    brain.apply_character_persona(profile.system_prompt, "Midori")

    assert brain.system_prompt == profile.system_prompt
    assert brain.gemini_system_prompt == profile.system_prompt
    assert brain.character_name == "Midori"
    # Jalur Ollama wajib memakai prompt profil, bukan SYSTEM Modelfile (Jane).
    assert brain.use_modelfile_system is False
    assert brain._has_custom_system() is True
    messages = brain.build_messages("halo")
    assert messages[0]["role"] == "system"
    assert messages[0]["content"] == profile.system_prompt
    assert len(brain.chat_history) == 0

    # Format bilingual + tag kanonik tetap dipertahankan setelah switch.
    assert "||" in brain.gemini_system_prompt
    for tag in CANONICAL_EMOTIONS:
        assert f"[{tag}]" in brain.gemini_system_prompt

    # Switch balik ke Jane Doe memulihkan persona Jane.
    jane = get_profile("jane-doe")
    brain.apply_character_persona(jane.system_prompt, "Jane")
    assert brain.system_prompt == jane.system_prompt
    assert brain.gemini_system_prompt == jane.system_prompt
    assert brain.character_name == "Jane"


def test_set_character_syncs_persona_greeting_and_framing() -> None:
    """Switch Jane Doe <-> Midori menyinkronkan persona, greeting, framing."""
    from core.llm import CharacterBrain
    from main import VTuberAssistant

    class FakeAvatar:
        def __init__(self):
            self.profiles = []
            self.greetings = []

        def set_character_profile(self, payload):
            self.profiles.append(dict(payload))

        def set_emotion(self, emotion):
            pass

        def show_subtitle(self, speaker, text):
            pass

        def add_chat_entry(self, role, speaker, text, jp_text="", emotion=""):
            self.greetings.append((speaker, text))

        def sync_settings(self, settings):
            pass

    class FakeVoice:
        _loaded = True

        def __init__(self):
            self.tts = None

        def apply_character_tts(self, tts_config):
            self.tts = dict(tts_config)

    assistant = VTuberAssistant.__new__(VTuberAssistant)
    assistant.brain = CharacterBrain()
    assistant.avatar = FakeAvatar()
    assistant.voice = FakeVoice()
    assistant.tts_enabled = False
    assistant.character_name = "Jane"
    assistant.active_character = "jane-doe"
    assistant.get_ui_settings = lambda: {"ok": True}

    assistant.set_character("midori")
    midori = get_profile("midori")
    assert assistant.character_name == "Midori"
    assert assistant.brain.system_prompt == midori.system_prompt
    assert assistant.brain.gemini_system_prompt == midori.system_prompt
    assert assistant.brain.model == "midori-jp"
    assert assistant.avatar.profiles[-1]["id"] == "midori"
    assert assistant.avatar.profiles[-1]["framing"]["scale_multiplier"] > 0
    speaker, greeting = assistant.avatar.greetings[-1]
    assert speaker == "Midori"
    assert greeting == midori.greeting
    assert "Jane" not in greeting

    assistant.set_character("jane-doe")
    jane = get_profile("jane-doe")
    assert assistant.character_name == "Jane"
    assert assistant.brain.system_prompt == jane.system_prompt
    assert assistant.brain.gemini_system_prompt == jane.system_prompt
    speaker, greeting = assistant.avatar.greetings[-1]
    assert speaker == "Jane"
    assert greeting == jane.greeting


def test_no_legacy_web_model_paths() -> None:
    config = (PROJECT_ROOT / "config" / "character_profiles.json").read_text(encoding="utf-8")
    assert "resources/web/model/" not in config
    assert "resources/web/models/" in config
