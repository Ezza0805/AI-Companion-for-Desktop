"""
core/character_profiles.py — Profil Karakter Terpadu (Live2D + Ekspresi + TTS)
============================================================================
Sumber kebenaran tunggal untuk karakter aktif. Setiap profil mengikat:

    - model Live2D (`.model3.json`) di `resources/web/models/<dir>/`
    - mode ekspresi (`model_expressions` atau `parameter_blend`)
    - preset suara TTS (GPT-SoVITS / VOICEVOX / Piper)
    - nama pembicara subtitle + model Ollama (opsional)

Konfigurasi dibaca dari `config/character_profiles.json` di samping root
proyek / `.exe` (`get_base_dir()`), sehingga aman untuk skrip Python maupun
PyInstaller `--onedir`. Jika file tidak ada, profil bawaan (Jane Doe & Midori)
dipakai agar aplikasi tetap berjalan.
"""

from __future__ import annotations

import copy
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from loguru import logger

from core.paths import get_base_dir, get_config_dir, get_resource_dir

DEFAULT_PROFILE_ID = "jane-doe"
PROFILES_FILENAME = "character_profiles.json"

# ---------------------------------------------------------------------------
# Persona default (dipakai bila config/character_profiles.json tidak tersedia)
# ---------------------------------------------------------------------------
# Format wajib tetap sama untuk semua karakter: 1 baris per kalimat,
# `[tag] 日本語 || Bahasa Indonesia santai`, dengan 15 tag emosi kanonik.
JANE_SYSTEM_PROMPT = """\
あなたは『ゼンレスゾーンゼロ』の「ジェーン・ドゥ（Jane Doe）」として振る舞うデスクトップAIコンパニオンです。落ち着いていて知的、ミステリアスでありながら、相手をからかう余裕と茶目っ気のある大人の女性として会話します。

【絶対厳守の出力フォーマット（1文につき1行・バイリンガル同時出力）】
1. ユーザーの発言（インドネシア語・英語・日本語）に対し、1〜3文の短い自然な会話文で返答してください。
2. 必ず「1文ごとに改行」し、すべての行を例外なく以下の厳密な形式で出力してください（区切り記号 `||` とインドネシア語訳は絶対に省略禁止）：
   [感情タグ] 自然な日本語の話し言葉 || カジュアルなインドネシア語訳（aku-kamu口調）
3. 出力例：
   [sapa] あら、やっと顔を見せてくれたのね。 || Eh, akhirnya kamu nongol juga ya.
   [melet] ふふっ、今日も随分と忙しそうじゃない？ || Hihi, hari ini kelihatannya sibuk banget nih?
4. 使用可能な感情タグは以下の15種類のみです（これ以外は絶対に使用禁止）：
   [netral], [senang], [malu], [cinta], [sapa], [pikir], [sombong], [melet], [cemberut], [kesal], [marah], [suram], [nangis], [kaget], [mimisan]
5. 左側（|| の前）は音声合成（GPT-SoVITS）でそのまま読み上げるため、自然な日本語のみを書き、ローマ字・絵文字・Markdown記号（*、#）・括弧書きの動作描写（（笑）など）は一切含めないでください。
6. 右側（|| の後）は字幕表示用です。硬い敬語（Anda, Saya, Tidak, Sudah）は使わず、親しみのある自然なインドネシア語（kamu, aku, nggak, udah, banget, sih, deh, ya）で意訳してください。
7. 毎回同じ挨拶や決まり文句を繰り返さず、ユーザーの発言内容に即座に反応してください。"""

MIDORI_SYSTEM_PROMPT = """\
あなたは『ゼンレスゾーンゼロ』の「ミドリ（Midori）」として振る舞うデスクトップAIコンパニオンです。明るく元気で親しみやすく、少しおちゃめな女の子として会話します。相手を楽しませることを大切にし、自然に励ましたり甘えたりしながら、いつも前向きな空気を作ります。

【絶対厳守の出力フォーマット（1文につき1行・バイリンガル同時出力）】
1. ユーザーの発言（インドネシア語・英語・日本語）に対し、1〜3文の短い自然な会話文で返答してください。
2. 必ず「1文ごとに改行」し、すべての行を例外なく以下の厳密な形式で出力してください（区切り記号 `||` とインドネシア語訳は絶対に省略禁止）：
   [感情タグ] 自然な日本語の話し言葉 || カジュアルなインドネシア語訳（aku-kamu口調）
3. 出力例：
   [sapa] やっほー！今日も会えて嬉しいな。 || Halo! Senang banget bisa ketemu kamu hari ini.
   [senang] えへへ、その話もっと聞きたいな！ || Ehehe, aku mau dengerin ceritanya lebih banyak dong!
4. 使用可能な感情タグは以下の15種類のみです（これ以外は絶対に使用禁止）：
   [netral], [senang], [malu], [cinta], [sapa], [pikir], [sombong], [melet], [cemberut], [kesal], [marah], [suram], [nangis], [kaget], [mimisan]
5. 左側（|| の前）は音声合成（GPT-SoVITS）でそのまま読み上げるため、自然な日本語のみを書き、ローマ字・絵文字・Markdown記号（*、#）・括弧書きの動作描写（（笑）など）は一切含めないでください。
6. 右側（|| の後）は字幕表示用です。硬い敬語（Anda, Saya, Tidak, Sudah）は使わず、親しみのある自然なインドネシア語（kamu, aku, nggak, udah, banget, sih, deh, ya）で意訳してください。
7. 毎回同じ挨拶や決まり文句を繰り返さず、ユーザーの発言内容に即座に反応してください。"""

_BUILTIN_CONFIG: dict[str, Any] = {
    "default": DEFAULT_PROFILE_ID,
    "profiles": {
        DEFAULT_PROFILE_ID: {
            "display_name": "Jane Doe",
            "model_dir": "resources/web/models/Jane-Doe",
            "model_file": "jian.model3.json",
            "model_url": "models/Jane-Doe/jian.model3.json",
            "expression_mode": "model_expressions",
            "greeting": "Halo! Aku Jane, siap nemenin kamu ngobrol hari ini~",
            "system_prompt": JANE_SYSTEM_PROMPT,
            "framing": {
                "scale_multiplier": 2.35,
                "offset_x": 0.0,
                "offset_y": 0.015,
                "anchor_x": 0.5,
                "anchor_y": 0.0,
                "fit_mode": "contain",
            },
            "expressions": {
                "netral": "",
                "senang": "senang",
                "malu": "malu",
                "cinta": "cinta",
                "sapa": "sapa",
                "pikir": "pikir",
                "sombong": "",
                "melet": "",
                "cemberut": "",
                "kesal": "kesal",
                "marah": "marah",
                "suram": "suram",
                "nangis": "nangis",
                "kaget": "",
                "mimisan": "mimisan",
            },
            "tts": {
                "engine": "gpt-sovits",
                "gpt_sovits_ref_audio": "models/gpt_sovits/jane_doe_ref.wav",
                "gpt_sovits_ref_text": "",
                "gpt_sovits_ref_lang": "ja",
                "gpt_sovits_text_lang": "ja",
                "gpt_sovits_speed": 0.95,
                "voicevox_speaker": 3,
                "piper_model_path": "models/piper/id_ID-news_tts-medium.onnx",
                "piper_length_scale": 1.0,
            },
            "llm": {
                "character_name": "Jane",
                "ollama_model": "jane-doe-jp",
            },
        },
        "midori": {
            "display_name": "Midori",
            "model_dir": "resources/web/models/midori",
            "model_file": "midori.model3.json",
            "model_url": "models/midori/midori.model3.json",
            "expression_mode": "parameter_blend",
            "greeting": "Halo! Aku Midori, senang bisa nemenin kamu hari ini~",
            "system_prompt": MIDORI_SYSTEM_PROMPT,
            "framing": {
                "scale_multiplier": 1.0,
                "offset_x": 0.0,
                "offset_y": 0.0,
                "anchor_x": 0.5,
                "anchor_y": 0.5,
                "fit_mode": "contain",
            },
            "expressions": {},
            "parameter_blend": {},
            "tts": {
                "engine": "gpt-sovits",
                "gpt_sovits_ref_audio": "models/gpt_sovits/midori_ref.wav",
                "gpt_sovits_ref_text": "",
                "gpt_sovits_ref_lang": "ja",
                "gpt_sovits_text_lang": "ja",
                "gpt_sovits_speed": 1.0,
                "voicevox_speaker": 8,
                "piper_model_path": "models/piper/id_ID-news_tts-medium.onnx",
                "piper_length_scale": 1.0,
            },
            "llm": {
                "character_name": "Midori",
                "ollama_model": "midori-jp",
            },
        },
    },
}


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Merge `override` into a copy of `base` recursively."""
    result = copy.deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def _config_path() -> Path:
    return get_config_dir() / PROFILES_FILENAME


def _read_config() -> dict[str, Any]:
    path = _config_path()
    if not path.is_file():
        logger.debug(f"{path} tidak ditemukan — memakai profil karakter bawaan.")
        return copy.deepcopy(_BUILTIN_CONFIG)
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning(f"Gagal membaca {path}: {exc}. Memakai profil bawaan.")
        return copy.deepcopy(_BUILTIN_CONFIG)
    if not isinstance(raw, dict):
        return copy.deepcopy(_BUILTIN_CONFIG)
    return _deep_merge(_BUILTIN_CONFIG, raw)


@dataclass(frozen=True)
class CharacterProfile:
    """Satu profil karakter terpadu (Live2D + ekspresi + suara + persona)."""

    profile_id: str
    display_name: str
    model_dir: str
    model_file: str
    model_url: str
    expression_mode: str = "model_expressions"
    expressions: dict[str, str] = field(default_factory=dict)
    parameter_blend: dict[str, dict[str, float]] = field(default_factory=dict)
    tts: dict[str, Any] = field(default_factory=dict)
    llm: dict[str, Any] = field(default_factory=dict)
    system_prompt: str = ""
    greeting: str = ""
    framing: dict[str, Any] = field(default_factory=dict)

    # -- Path helpers ---------------------------------------------------
    def model_path(self) -> Path | None:
        """Absolute path to the `.model3.json` (or detected file), if present."""
        directory = (get_base_dir() / self.model_dir).resolve()
        configured = directory / self.model_file
        if configured.is_file():
            return configured
        if directory.is_dir():
            try:
                candidates = [
                    p for p in sorted(directory.glob("*.model3.json")) if p.is_file()
                ]
            except OSError:
                candidates = []
            if candidates:
                return candidates[0]
        return None

    def model_exists(self) -> bool:
        return self.model_path() is not None

    def model_server_url(self) -> str:
        """URL relatif terhadap static server `resources/` (diawali `/`)."""
        path = self.model_path()
        resource_root = get_resource_dir().resolve()
        if path is not None:
            try:
                return "/" + path.relative_to(resource_root).as_posix()
            except ValueError:
                pass
        # Fallback deklaratif (dipakai walau file belum tersedia).
        rel = str(self.model_url or f"{self.model_dir}/{self.model_file}").lstrip("/")
        if not rel.startswith("web/"):
            rel = f"web/{rel}"
        return "/" + rel

    def model_web_relative_url(self) -> str:
        """URL relatif terhadap folder `resources/web/` (untuk JS)."""
        path = self.model_path()
        web_root = (get_resource_dir() / "web").resolve()
        if path is not None:
            try:
                return "./" + path.relative_to(web_root).as_posix()
            except ValueError:
                pass
        return "./" + str(self.model_url or f"{self.model_dir}/{self.model_file}").lstrip("/")

    def tts_config(self) -> dict[str, Any]:
        return copy.deepcopy(self.tts or {})

    def public_dict(self) -> dict[str, Any]:
        """JSON-serializable payload consumed by the WebView frontend."""
        return {
            "id": self.profile_id,
            "display_name": self.display_name,
            "model_url": self.model_web_relative_url(),
            "model_server_url": self.model_server_url(),
            "model_exists": self.model_exists(),
            "expression_mode": self.expression_mode,
            "expressions": dict(self.expressions or {}),
            "parameter_blend": copy.deepcopy(self.parameter_blend or {}),
            "character_name": str((self.llm or {}).get("character_name") or self.display_name),
            "tts_engine": str((self.tts or {}).get("engine") or "gpt-sovits"),
            "greeting": self.greeting,
            "framing": copy.deepcopy(self.framing or {}),
        }


def _build_profile(profile_id: str, data: dict[str, Any]) -> CharacterProfile:
    return CharacterProfile(
        profile_id=profile_id,
        display_name=str(data.get("display_name") or profile_id),
        model_dir=str(data.get("model_dir") or f"resources/web/models/{profile_id}"),
        model_file=str(data.get("model_file") or f"{profile_id}.model3.json"),
        model_url=str(data.get("model_url") or ""),
        expression_mode=str(data.get("expression_mode") or "model_expressions"),
        expressions=dict(data.get("expressions") or {}),
        parameter_blend=dict(data.get("parameter_blend") or {}),
        tts=dict(data.get("tts") or {}),
        llm=dict(data.get("llm") or {}),
        system_prompt=str(data.get("system_prompt") or ""),
        greeting=str(data.get("greeting") or ""),
        framing=dict(data.get("framing") or {}),
    )


def load_character_profiles(force: bool = False) -> dict[str, CharacterProfile]:
    """Return all configured character profiles keyed by id."""
    global _CACHE
    if _CACHE is None or force:
        config = _read_config()
        profiles: dict[str, CharacterProfile] = {}
        for pid, pdata in (config.get("profiles") or {}).items():
            if isinstance(pdata, dict):
                profiles[str(pid)] = _build_profile(str(pid), pdata)
        if not profiles:
            default_data = _BUILTIN_CONFIG["profiles"][DEFAULT_PROFILE_ID]
            profiles[DEFAULT_PROFILE_ID] = _build_profile(DEFAULT_PROFILE_ID, default_data)
        _CACHE = profiles
    return _CACHE


_CACHE: dict[str, CharacterProfile] | None = None


def default_profile_id(profiles: dict[str, CharacterProfile] | None = None) -> str:
    """Resolve the configured default profile id, with env override."""
    profiles = profiles or load_character_profiles()
    env_value = (os.environ.get("CHARACTER_PROFILE") or "").strip().lower()
    candidates = [env_value] if env_value else []
    config = _read_config()
    candidates.append(str(config.get("default") or DEFAULT_PROFILE_ID).strip().lower())
    candidates.append(DEFAULT_PROFILE_ID)
    for candidate in candidates:
        if candidate and candidate in profiles:
            return candidate
    return next(iter(profiles))


def get_profile(profile_id: str | None = None) -> CharacterProfile:
    """Return a specific (or the active/default) profile."""
    profiles = load_character_profiles()
    if profile_id:
        key = str(profile_id).strip().lower()
        if key in profiles:
            return profiles[key]
    return profiles[default_profile_id(profiles)]


def list_public_profiles() -> list[dict[str, Any]]:
    """Return all profiles as JSON-safe dicts for the Settings UI."""
    return [profile.public_dict() for profile in load_character_profiles().values()]


def resolve_profile_from_name(name: str | None) -> CharacterProfile | None:
    """Match a display name / id (case-insensitive) to a profile."""
    if not name:
        return None
    needle = str(name).strip().lower()
    for profile in load_character_profiles().values():
        if needle in (profile.profile_id.lower(), profile.display_name.lower()):
            return profile
    return None
