"""
core/llm.py — CharacterBrain: Modul LLM Karakter VTuber
==============================================================================
Berkomunikasi ke Ollama di PC Server via httpx.AsyncClient.

Format output:
  Setiap kalimat diawali tag ekspresi dalam kurung siku:
  "[sapa] やあ、お疲れ様。 [senang] ちょうどあなたのことを観察していたところよ。"

Pipeline:
  1. Susun messages = [system opsional] + [memori jangka panjang] + sliding_window + pesan user
  2. Kirim ke Ollama /api/chat (stream=True / stream=False)
  3. Parse setiap blok `[tag] kalimat` menjadi daftar `SpeechSegment` (Pydantic)
  4. Sanitasi setiap kalimat agar bersih untuk TTS & avatar Live2D
  5. Update sliding window chat_history

Gunakan (async):
    from core.llm import CharacterBrain
    brain = CharacterBrain()
    response = await brain.chat("Halo Jane, lagi ngapain?")
    for seg in response.segments:
        print(seg.emosi, seg.teks)

Dependensi (install di .venv):
    pip install httpx pydantic python-dotenv loguru
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import time
from collections import deque
from pathlib import Path
from typing import AsyncIterator, Literal, Optional

import httpx
from dotenv import load_dotenv
from loguru import logger
from pydantic import BaseModel, Field, field_validator

# Google AI Studio (Gemini) — opsional; fallback Ollama bila paket tak terpasang.
try:  # pragma: no cover
    from google import genai as _genai
    from google.genai import types as _genai_types

    _GENAI_AVAILABLE = True
except Exception:  # noqa: BLE001
    _genai = None
    _genai_types = None
    _GENAI_AVAILABLE = False

# Resolusi path dinamis (script & `.exe` frozen) — core/paths.py
from core.paths import get_base_dir

# ---------------------------------------------------------------------------
# Load .env
# ---------------------------------------------------------------------------
_ENV_PATH = get_base_dir() / ".env"
load_dotenv(dotenv_path=_ENV_PATH, override=True)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _clean_env_value(raw: str | None) -> str:
    """Trim whitespace and a single matching pair of surrounding quotes."""
    if raw is None:
        return ""
    value = str(raw).strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
        value = value[1:-1].strip()
    return value


def _env_str(key: str, default: str) -> str:
    value = _clean_env_value(os.environ.get(key))
    return value if value else str(default).strip()


def _env_float(key: str, default: float) -> float:
    try:
        return float(_clean_env_value(os.environ.get(key)))
    except (ValueError, TypeError):
        return default


def _env_int(key: str, default: int) -> int:
    try:
        return int(_clean_env_value(os.environ.get(key)))
    except (ValueError, TypeError):
        return default


def _env_bool(key: str, default: bool) -> bool:
    raw = os.environ.get(key)
    if raw is None:
        return default
    return _clean_env_value(raw).lower() in ("1", "true", "yes", "on")


def _env_key(key: str) -> str:
    return _clean_env_value(os.environ.get(key))


def _safe_response_text(resp: "httpx.Response", limit: int = 200) -> str:
    """Ambil body respons tanpa pernah melempar `httpx.ResponseNotRead`."""
    try:
        return resp.text[:limit]
    except Exception:  # noqa: BLE001
        pass
    try:
        raw = resp.content  # type: ignore[attr-defined]
    except Exception:  # noqa: BLE001
        return ""
    if isinstance(raw, (bytes, bytearray)):
        return bytes(raw).decode("utf-8", errors="replace")[:limit]
    return str(raw)[:limit]


# ---------------------------------------------------------------------------
# Daftar 15 Tag Ekspresi & Skema Pydantic
# ---------------------------------------------------------------------------

EmotionType = Literal[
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
]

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

_EMOTION_ALIASES: dict[str, str] = {
    "berpikir": "pikir",
    "sedih": "nangis",
    "bahagia": "senang",
    "gembira": "senang",
    "terkejut": "kaget",
    "bingung": "pikir",
}


def normalize_emotion(tag: str) -> str:
    """Normalisasi nama tag ekspresi ke salah satu dari 15 tag valid (fallback: 'netral')."""
    val = str(tag or "").strip().lower()
    val = _EMOTION_ALIASES.get(val, val)
    if val not in VALID_EMOTIONS:
        if val:
            logger.warning(f"Tag emosi tidak dikenal '{tag}', fallback ke 'netral'.")
        return "netral"
    return val


# ---------------------------------------------------------------------------
# Sanitasi teks untuk TTS
# ---------------------------------------------------------------------------

_RE_BINTANG = re.compile(r"\*[^*]*\*")                 # *teks aksi*
_RE_KURUNG_BUKA = re.compile(r"\([^)]*\)")             # (teks dalam kurung)
_RE_KURUNG_JP = re.compile(r"（[^）]*）")              # （teks dalam kurung penuh Jepang）
_RE_CHAR_NAME_PREFIX = re.compile(
    r"^\s*(?:Jian|Jane(?:\s+Doe)?)\s*[:：]\s*",
    re.IGNORECASE,
)
_RE_STRAY_TAG = re.compile(r"\[[^\]]*\]")              # tag [..] sisa yang tidak ter-parse
_RE_MARKDOWN_H = re.compile(r"^#{1,6}\s+", re.M)       # ## Heading
_RE_MARKDOWN_BULLET = re.compile(r"^\s*[-*+]\s+", re.M)
_RE_MARKDOWN_BOLD = re.compile(r"\*{1,2}([^*]+)\*{1,2}")
_RE_MARKDOWN_CODE = re.compile(r"`[^`]*`")
_RE_STRAY_TAG_OPEN = re.compile(r"\[[a-zA-Z_]*\s*$")   # sisa pembuka tag tanpa penutup di akhir
_RE_EMOJI = re.compile(
    "["
    "\U00010000-\U0010ffff"
    "\U0001F600-\U0001F64F"
    "\U0001F300-\U0001F5FF"
    "\U0001F680-\U0001F6FF"
    "\U0001F1E0-\U0001F1FF"
    "\u2600-\u26FF"
    "\u2700-\u27BF"
    "]+",
    flags=re.UNICODE,
)
_RE_MULTI_SPACE = re.compile(r"\s{2,}")


def sanitize_for_tts(text: str) -> str:
    """Bersihkan kalimat dari narasi *...*, (...), （...）, Markdown, emoji, dan tag sisa."""
    text = _RE_BINTANG.sub("", text)
    text = _RE_KURUNG_BUKA.sub("", text)
    text = _RE_KURUNG_JP.sub("", text)
    text = _RE_STRAY_TAG.sub("", text)
    text = _RE_MARKDOWN_H.sub("", text)
    text = _RE_MARKDOWN_BULLET.sub("", text)
    text = _RE_MARKDOWN_BOLD.sub(r"\1", text)
    text = _RE_MARKDOWN_CODE.sub("", text)
    text = _RE_EMOJI.sub("", text)
    text = text.replace("/", " ").replace("\\", " ")
    text = _RE_MULTI_SPACE.sub(" ", text)
    # Buang sisa pembuka tag `[emosi` tanpa penutup `]` (mis. akhir stream terputus)
    text = _RE_STRAY_TAG_OPEN.sub("", text)
    return text.strip()


# ---------------------------------------------------------------------------
# Pemisah bilingual & tag emosi (Gemini 1-pass: `[tag] JP || ID`)
# ---------------------------------------------------------------------------

BILINGUAL_SEPARATOR = "||"
_RE_ID_ENDING = re.compile(r"[.!?\n]")



_RE_LEAKED_META = re.compile(
    r"(^[:\-*\s]*or\s+line\s*\d|^[,\s]*natural\.\s*\d|^maaf,\s*teks\b|^line\s*\d+\s*:)",
    re.IGNORECASE,
)

def _is_leaked_meta_text(text: str) -> bool:
    t = str(text or "").strip()
    if not t:
        return True
    return bool(_RE_LEAKED_META.search(t))


def _clean_side(text: str) -> str:
    return sanitize_for_tts(str(text or "")).strip()


def _strip_translation_for_history(text: str) -> str:
    """Simpan riwayat HANYA Jepang + tag emosi; buang `|| terjemahan`."""
    raw = str(text or "").replace("\r\n", "\n").replace("\r", "\n")
    out_lines: list[str] = []
    for line in raw.split("\n"):
        if not line.strip():
            continue
        if BILINGUAL_SEPARATOR in line:
            head, _, _tail = line.partition(BILINGUAL_SEPARATOR)
            line = head.rstrip()
        line = line.strip()
        if line:
            out_lines.append(line)
    return "\n".join(out_lines).strip()


# ---------------------------------------------------------------------------
# System Prompt Default (dikosongkan agar SYSTEM bawaan Modelfile Ollama aktif)
# ---------------------------------------------------------------------------

JIAN_SYSTEM_PROMPT = ""

# Alias kompatibel
SYSTEM_PROMPT = JIAN_SYSTEM_PROMPT


# ---------------------------------------------------------------------------
# Models Output
# ---------------------------------------------------------------------------

class SpeechSegment(BaseModel):
    """Satu kalimat/segmen ucapan dengan tag ekspresinya masing-masing."""

    emosi: EmotionType = "netral"
    teks: str = ""

    @field_validator("emosi", mode="before")
    @classmethod
    def _validate_emosi(cls, v: str) -> str:
        return normalize_emotion(v)

    @field_validator("teks", mode="before")
    @classmethod
    def _validate_teks(cls, v: str) -> str:
        return sanitize_for_tts(str(v))


class VTuberResponse(BaseModel):
    """
    Respons lengkap dari CharacterBrain:
      - segments : daftar kalimat berpasangan [emosi, teks] untuk TTS + Live2D per kalimat
      - emosi    : emosi utama/awal (untuk kompatibilitas cepat)
      - jawaban  : gabungan teks bersih seluruh kalimat (tanpa tag)
      - raw_text : teks asli bertag dari model
    """

    segments: list[SpeechSegment] = Field(default_factory=list)
    emosi: EmotionType = "netral"
    jawaban: str = ""
    raw_text: str = ""

    @field_validator("emosi", mode="before")
    @classmethod
    def _validate_emosi(cls, v: str) -> str:
        return normalize_emotion(v)

    @field_validator("jawaban", mode="before")
    @classmethod
    def _validate_jawaban(cls, v: str) -> str:
        return sanitize_for_tts(str(v))


# ---------------------------------------------------------------------------
# Few-Shot Examples (kompatibilitas referensi)
# ---------------------------------------------------------------------------

_FEW_SHOT_MESSAGES: list[dict[str, str]] = []

# ---------------------------------------------------------------------------
# Fallback responses — saat jaringan ke Ollama gagal
# ---------------------------------------------------------------------------

_FALLBACK_RAW = [
    "[pikir] Eh bentar ya, sinyal otakku lagi agak nge-lag nih. [malu] Coba ngomong lagi dong!",
    "[kaget] Loh kok barusan suaranya kayak ketelen angin? [netral] Ulangin sekali lagi dong!",
    "[cemberut] Yah, koneksiku lagi ngambek nih sebentar. [senang] Tapi sekarang aku udah siap dengerin lagi kok!",
]
_fallback_idx = 0


# ---------------------------------------------------------------------------
# Parser `[tag] kalimat`
# ---------------------------------------------------------------------------

_RE_TAG_SEGMENT = re.compile(r"\[([a-zA-Z_]+)\]\s*([^\[]*)")


def parse_tagged_response(raw_content: str) -> VTuberResponse:
    """
    Parse teks berformat `[tag] kalimat [tag] kalimat` menjadi VTuberResponse.
    Setiap segmen divalidasi dengan SpeechSegment & disanitasi untuk TTS.
    """
    raw = str(raw_content or "").strip()
    if not raw:
        seg = SpeechSegment(emosi="netral", teks="Hmm, kamu ngomong sesuatu tadi?")
        return VTuberResponse(
            segments=[seg],
            emosi=seg.emosi,
            jawaban=seg.teks,
            raw_text="[netral] Hmm, kamu ngomong sesuatu tadi?",
        )

    # Hapus prefiks nama karakter ("Jian:", "Jane:", "Jane Doe:" dengan ':' atau '：') jika model menirunya
    raw_clean_prefix = _RE_CHAR_NAME_PREFIX.sub("", raw)

    segments: list[SpeechSegment] = []
    matches = list(_RE_TAG_SEGMENT.finditer(raw_clean_prefix))

    if matches:
        # Jika ada teks sebelum tag pertama, jadikan segmen netral di awal
        leading = sanitize_for_tts(raw_clean_prefix[: matches[0].start()])
        if leading:
            segments.append(SpeechSegment(emosi="netral", teks=leading))

        for m in matches:
            tag = normalize_emotion(m.group(1))
            sentence = sanitize_for_tts(m.group(2))
            if sentence:
                segments.append(SpeechSegment(emosi=tag, teks=sentence))
            elif not segments:
                # Simpan sementara jika belum ada teks sama sekali
                segments.append(SpeechSegment(emosi=tag, teks=""))

    # Jika tidak ada segmen valid (misal model tidak mengeluarkan tag sama sekali)
    segments = [s for s in segments if s.teks]
    if not segments:
        fallback_text = sanitize_for_tts(raw_clean_prefix)
        if not fallback_text:
            fallback_text = "Hmm, aku kurang nangkep barusan."
        segments = [SpeechSegment(emosi="netral", teks=fallback_text)]

    full_jawaban = " ".join(s.teks for s in segments).strip()
    primary_emosi = segments[0].emosi

    return VTuberResponse(
        segments=segments,
        emosi=primary_emosi,
        jawaban=full_jawaban,
        raw_text=raw_clean_prefix,
    )


def _next_fallback() -> VTuberResponse:
    global _fallback_idx
    raw = _FALLBACK_RAW[_fallback_idx % len(_FALLBACK_RAW)]
    _fallback_idx += 1
    return parse_tagged_response(raw)


# ---------------------------------------------------------------------------
# Pemecahan kalimat / klausa untuk Sentence-Level Streaming
# ---------------------------------------------------------------------------

# Batas kalimat/klausa: titik, seru, tanya, gelombang (~), newline, serta tanda baca Jepang (。！？).
SENTENCE_ENDINGS: tuple[str, ...] = (".", "!", "?", "~", "\n", "。", "！", "？")

_RE_EMOTION_TAG = re.compile(r"\[([a-zA-Z_]+)\]")            # tag ekspresi [senang]
_RE_EMOTION_TAG_AT = re.compile(r"\[([a-zA-Z_]+)\]")         # dipakai .match(buf, i)
_RE_ANY_TAG = re.compile(r"\[[a-zA-Z_]+\]")
_RE_SENTENCE_BOUNDARY = re.compile(r"[.!?~\n。！？]")
_RE_LEADING_TAG = re.compile(r"^\s*\[([a-zA-Z_]+)\]\s*")


def strip_emotion_tags(text: str) -> str:
    """Hapus seluruh tag `[emosi]` (+ tag sisa) dari teks; kembalikan string bersih."""
    cleaned = _RE_ANY_TAG.sub("", str(text or ""))
    cleaned = _RE_STRAY_TAG.sub("", cleaned)
    cleaned = _RE_STRAY_TAG_OPEN.sub("", cleaned)
    cleaned = _RE_MULTI_SPACE.sub(" ", cleaned)
    return cleaned.strip()


def extract_emotion(text: str, default: str = "netral") -> tuple[str, str]:
    """
    Ekstrak tag emosi di AWAL atau DI DALAM respons LLM.

    Kembalikan (emosi_kanonik, teks_bersih_tanpa_tag). Emosi pertama yang
    ditemukan dipakai; jika tak ada, `default`. Tag `[emosi]` dihapus dari teks
    sehingga aman untuk TTS & kotak subtitle.
    """
    raw = str(text or "")
    m = _RE_EMOTION_TAG.search(raw)
    if m:
        emotion = normalize_emotion(m.group(1))
    else:
        emotion = normalize_emotion(default)
    cleaned = sanitize_for_tts(strip_emotion_tags(raw))
    return emotion, cleaned


def split_sentences(text: str) -> list[str]:
    """
    Pecah teks menjadi daftar kalimat/klausa pada batas `.`, `!`, `?`, `~`, `\\n`, `。`, `！`, `？`.

    - Tag emosi `[emosi]` tidak ikut terbawa (bersih untuk TTS).
    - Titik desimal (mis. `1.5`) tidak dianggap batas kalimat.
    - Klausa kosong dibuang.
    """
    raw = str(text or "")
    if not raw.strip():
        return []

    raw = raw.replace("\r\n", "\n").replace("\r", "\n")

    pieces: list[str] = []
    start = 0
    n = len(raw)
    for m in _RE_SENTENCE_BOUNDARY.finditer(raw):
        p = m.group(0)
        i = m.start()
        if p == "." and 0 < i < n - 1 and raw[i - 1].isdigit() and raw[i + 1].isdigit():
            continue
        seg = raw[start:m.end()].strip()
        if seg:
            pieces.append(seg)
        start = m.end()

    tail = raw[start:].strip()
    if tail:
        pieces.append(tail)

    out: list[str] = []
    for piece in pieces:
        cleaned = sanitize_for_tts(strip_emotion_tags(piece))
        if cleaned and any(ch.isalnum() for ch in cleaned):
            out.append(cleaned)
    return out


def _is_tag_prefix(s: str) -> bool:
    """True jika `s` bisa menjadi awal tag `[emosi` (belum ada `]`)."""
    if not s.startswith("["):
        return False
    rest = s[1:]
    if "]" in rest:
        return False
    return rest == "" or re.fullmatch(r"[a-zA-Z_]*", rest) is not None


class StreamingSegmentParser:
    """
    Parser inkremental untuk streaming token LLM -> `SpeechSegment`.

    Menerima potongan token lewat `feed()`, melacak emosi kanonik saat ini
    (tag `[emosi]` di awal atau di dalam), memecah per kalimat/klausa pada
    `. ! ? ~ \\n 。 ！ ？`, membersihkan teks untuk TTS/subtitle, dan memancarkan
    `SpeechSegment` hanya ketika satu kalimat benar-benar lengkap.
    """

    def __init__(self, default_emotion: str = "netral") -> None:
        self.emotion: str = normalize_emotion(default_emotion)
        self.full_raw: str = ""
        self._buf: str = ""
        self._parts: list[str] = []
        self._emitted: list[SpeechSegment] = []
        self._prefix_checked: bool = False

    def feed(self, token: str) -> list[SpeechSegment]:
        """Suap satu potongan token; kembalikan kalimat-kalimat yang baru selesai."""
        token = str(token or "")
        if not token:
            return []
        self.full_raw += token
        self._buf += token
        self._scan(final=False)
        return self._drain()

    def flush(self) -> list[SpeechSegment]:
        """Akhiri stream; pancarkan sisa kalimat di buffer."""
        self._scan(final=True)
        self._finish_sentence()
        self._buf = ""
        return self._drain()

    @property
    def pending_text(self) -> str:
        """Teks belum-lengkap saat ini (belum jadi kalimat)."""
        return "".join(self._parts).strip()

    def _drain(self) -> list[SpeechSegment]:
        out = self._emitted
        self._emitted = []
        return out

    def _finish_sentence(self) -> None:
        text = "".join(self._parts).strip()
        self._parts = []
        if not text:
            return
        if not self._prefix_checked:
            text = _RE_CHAR_NAME_PREFIX.sub("", text).strip()
        cleaned = sanitize_for_tts(strip_emotion_tags(text))
        if cleaned and any(ch.isalnum() for ch in cleaned):
            self._prefix_checked = True
            self._emitted.append(SpeechSegment(emosi=self.emotion, teks=cleaned))

    def _scan(self, final: bool) -> None:
        buf = self._buf
        i = 0
        n = len(buf)
        while i < n:
            ch = buf[i]

            if ch == "[":
                m = _RE_EMOTION_TAG_AT.match(buf, i)
                if m:
                    self._finish_sentence()
                    self.emotion = normalize_emotion(m.group(1))
                    i = m.end()
                    continue
                if not final and _is_tag_prefix(buf[i:]):
                    break
                self._parts.append(ch)
                i += 1
                continue

            if ch in SENTENCE_ENDINGS:
                self._parts.append(ch)
                self._finish_sentence()
                i += 1
                continue

            self._parts.append(ch)
            i += 1

        self._buf = buf[i:]
        if final:
            self._buf = ""


class BilingualSegmentParser:
    """Parser streaming output Gemini 1-pass bilingual `[tag] JP || ID`."""

    def __init__(self, default_emotion: str = "netral") -> None:
        self.emotion: str = normalize_emotion(default_emotion)
        self.full_raw: str = ""
        self._buf: str = ""
        self._emitted: list[SpeechSegment] = []

    def feed(self, token: str) -> list[SpeechSegment]:
        token = str(token or "")
        if not token:
            return []
        self.full_raw += token
        self._buf += token
        self._scan(final=False)
        return self._drain()

    def flush(self) -> list[SpeechSegment]:
        self._scan(final=True)
        self._buf = ""
        return self._drain()

    def _drain(self) -> list[SpeechSegment]:
        out = self._emitted
        self._emitted = []
        return out

    def _scan(self, final: bool) -> None:
        while True:
            self._buf = self._buf.lstrip()
            m = _RE_LEADING_TAG.match(self._buf)
            if m:
                self.emotion = normalize_emotion(m.group(1))
                self._buf = self._buf[m.end():]
                continue
            seg, consumed = self._extract_one(self._buf, final)
            if seg is None:
                return
            self._emitted.append(seg)
            self._buf = self._buf[consumed:]

    def _extract_one(self, buf: str, final: bool) -> tuple[Optional[SpeechSegment], int]:
        sep = buf.find(BILINGUAL_SEPARATOR)
        if sep < 0:
            if final and buf.strip():
                text = _clean_side(strip_emotion_tags(buf))
                if text and any(ch.isalnum() for ch in text):
                    return SpeechSegment(emosi=self.emotion, teks=text), len(buf)
            return None, 0
        jp = _clean_side(buf[:sep])
        rest = buf[sep + len(BILINGUAL_SEPARATOR):]
        m = _RE_ID_ENDING.search(rest)
        if m is None:
            if not final:
                return None, 0
            id_part = _clean_side(rest)
            end = len(rest)
        else:
            id_part = _clean_side(rest[: m.end()])
            end = m.end()
        consumed = sep + len(BILINGUAL_SEPARATOR) + end
        if not jp and not id_part:
            return None, consumed
        if id_part and jp:
            teks = f"{jp} {BILINGUAL_SEPARATOR} {id_part}"
        elif jp:
            teks = jp
        else:
            teks = id_part
        if not any(ch.isalnum() for ch in teks):
            return None, consumed
        return SpeechSegment(emosi=self.emotion, teks=teks), consumed


def _extract_gemini_text(chunk) -> str:
    if chunk is None:
        return ""
    try:
        text = getattr(chunk, "text", None)
    except Exception:  # noqa: BLE001
        text = None
    return "" if text is None else str(text)


def _gemini_safety_settings():
    """BLOCK_ONLY_HIGH untuk 4 kategori utama."""
    if _genai_types is None:
        return None
    hc = _genai_types.HarmCategory
    ht = _genai_types.HarmBlockThreshold
    cats = [
        hc.HARM_CATEGORY_HARASSMENT,
        hc.HARM_CATEGORY_HATE_SPEECH,
        hc.HARM_CATEGORY_SEXUALLY_EXPLICIT,
        hc.HARM_CATEGORY_DANGEROUS_CONTENT,
    ]
    out = []
    for cat in cats:
        try:
            out.append(_genai_types.SafetySetting(category=cat, threshold=ht.BLOCK_ONLY_HIGH))
        except Exception:  # noqa: BLE001
            continue
    return out or None


# ---------------------------------------------------------------------------
# System Prompt Gemini (1-Pass Bilingual Jane Doe)
# ---------------------------------------------------------------------------

GEMINI_SYSTEM_PROMPT = """\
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

# ---------------------------------------------------------------------------
# CharacterBrain
# ---------------------------------------------------------------------------

_ACTIVE_BRAIN: Optional["CharacterBrain"] = None


def get_active_brain() -> Optional["CharacterBrain"]:
    return _ACTIVE_BRAIN


class CharacterBrain:
    """
    Otak karakter VTuber berbasis Ollama LLM.

    Jika `JIAN_SYSTEM_PROMPT` kosong (default) atau `USE_MODELFILE_SYSTEM=true`,
    Ollama akan menggunakan 100% blok `SYSTEM` yang dikompilasi di `Modelfile`.
    """

    def __init__(self) -> None:
        self.base_url: str = _env_str("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
        self.model: str = _env_str("OLLAMA_MODEL", "jane-doe-jp")
        self.translator_model: str = _env_str("OLLAMA_TRANSLATOR_MODEL", "jane-translator")
        self.timeout: float = _env_float("LLM_TIMEOUT", 30.0)

        # System prompt opsional via .env; default USE_MODELFILE_SYSTEM=true agar Modelfile aktif
        self.use_modelfile_system: bool = _env_bool("USE_MODELFILE_SYSTEM", True)
        self.system_prompt: str = _env_str("JIAN_SYSTEM_PROMPT", JIAN_SYSTEM_PROMPT)

        # --- Hybrid LLM: Google AI Studio (Gemini) primary + Ollama lokal fallback ---
        self.llm_provider: str = (_env_str("LLM_PROVIDER", "hybrid").strip().lower() or "hybrid")
        if self.llm_provider not in ("hybrid", "gemini", "ollama"):
            logger.warning(f"LLM_PROVIDER '{self.llm_provider}' tidak dikenal, pakai 'hybrid'.")
            self.llm_provider = "hybrid"
        self.gemini_api_key: str = _env_key("GEMINI_API_KEY")
        self.gemini_model: str = _env_str("GEMINI_MODEL", "gemini-2.5-flash-lite")
        self.gemini_timeout: float = _env_float("GEMINI_TIMEOUT", 8.0)
        self.gemini_system_prompt: str = GEMINI_SYSTEM_PROMPT
        self.gemini_client = None
        if self.gemini_api_key and _GENAI_AVAILABLE and self.llm_provider in ("hybrid", "gemini"):
            try:
                self.gemini_client = _genai.Client(api_key=self.gemini_api_key)
                logger.info(
                    f"Gemini client aktif (model={self.gemini_model}, provider={self.llm_provider})."
                )
            except Exception as e:  # noqa: BLE001
                logger.warning(f"Gemini client gagal diinisialisasi: {e}; pakai Ollama lokal.")
                self.gemini_client = None

        # --- Tahap 7: Memori jangka panjang lintas sesi (SQLite) ---
        self.enable_long_term_memory: bool = _env_bool("ENABLE_LONG_TERM_MEMORY", True)
        self.memory = None
        if self.enable_long_term_memory:
            try:
                from core.memory import CompanionMemory

                self.memory = CompanionMemory(enabled=True)
            except Exception as e:
                logger.warning(f"Memori jangka panjang dinonaktifkan: {e}")
                self.memory = None

        # --- Tahap 7: On-demand screen awareness (vision) ---
        self.enable_vision: bool = _env_bool("ENABLE_VISION", False)
        self.vision_model: str = _env_str("OLLAMA_VISION_MODEL", "")

        # --- Sliding Window Context (collections.deque) ---
        self.max_history_turns: int = self._read_max_history_turns()
        self.max_history: int = max(0, self.max_history_turns * 2)
        self.maxlen: int = self.max_history
        self.chat_history: deque[dict[str, str]] = deque(
            maxlen=self.max_history if self.max_history > 0 else None
        )

        self._client: Optional[httpx.AsyncClient] = None

        global _ACTIVE_BRAIN
        _ACTIVE_BRAIN = self

        logger.debug(
            f"CharacterBrain init: model={self.model} "
            f"base_url={self.base_url} timeout={self.timeout}s "
            f"max_history_turns={self.max_history_turns} maxlen={self.max_history} "
            f"custom_system={bool(not self.use_modelfile_system and self.system_prompt)}"
        )

    @staticmethod
    def _read_max_history_turns() -> int:
        raw_turns = os.environ.get("MAX_HISTORY_TURNS")
        if raw_turns is not None and raw_turns.strip() != "":
            try:
                return max(1, int(raw_turns.strip()))
            except ValueError:
                pass
        raw_msgs = os.environ.get("MAX_HISTORY_MESSAGES")
        if raw_msgs is not None and raw_msgs.strip() != "":
            try:
                return max(1, int(raw_msgs.strip()) // 2)
            except ValueError:
                pass
        return 10

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(
                base_url=self.base_url,
                timeout=httpx.Timeout(
                    connect=5.0,
                    read=self.timeout,
                    write=5.0,
                    pool=5.0,
                ),
                headers={"Content-Type": "application/json"},
            )
        return self._client

    async def close(self) -> None:
        """Tutup HTTP client. Panggil saat shutdown."""
        if self._client and not self._client.is_closed:
            await self._client.aclose()
            logger.debug("CharacterBrain HTTP client ditutup.")

    def _trim_history(self) -> None:
        if self.max_history <= 0:
            self.chat_history.clear()
            return
        while len(self.chat_history) > self.max_history:
            self.chat_history.popleft()

    def _append_history(self, user_text: str, raw_text: str) -> None:
        self.chat_history.append({"role": "user", "content": user_text.strip()})
        self.chat_history.append({"role": "assistant", "content": str(raw_text or "").strip()})
        self._trim_history()
        self._remember(user_text)

    def _remember(self, user_text: str) -> None:
        if self.memory is None:
            return
        try:
            self.memory.remember_from_user(user_text)
        except Exception as e:
            logger.debug(f"memori remember_from_user error: {e}")

    def _has_custom_system(self) -> bool:
        return bool(not self.use_modelfile_system and self.system_prompt)

    def build_messages(self, user_text: str) -> list[dict[str, str]]:
        """
        Susun payload messages untuk Ollama:
            - Hanya menyertakan `system` jika `JIAN_SYSTEM_PROMPT` diisi & `USE_MODELFILE_SYSTEM=false`;
              jika tidak, Ollama otomatis memakai `SYSTEM` dari `Modelfile`.
            - Memori jangka panjang ringkas (opsional)
            - Sliding window deque(maxlen=MAX_HISTORY_TURNS*2)
            - Pesan user saat ini
        """
        history = [m for m in self.chat_history if m.get("role") in ("user", "assistant")]
        messages: list[dict[str, str]] = []

        if self._has_custom_system():
            messages.append({"role": "system", "content": self.system_prompt})

        memory_msg = self._memory_message(str(user_text or ""))
        if memory_msg is not None:
            messages.append(memory_msg)

        for m in history:
            content = _strip_translation_for_history(m["content"]) if m["role"] == "assistant" else m["content"]
            messages.append({"role": m["role"], "content": content})
        messages.append({"role": "user", "content": str(user_text or "").strip()})
        return messages

    def _select_model(self, images: Optional[list[str]]) -> str:
        if images and self.vision_model:
            return self.vision_model
        return self.model

    def _memory_message(self, query: str) -> Optional[dict[str, str]]:
        if self.memory is None:
            return None
        try:
            mems = self.memory.get_relevant_memories(query, limit=6)
        except Exception as e:
            logger.debug(f"get_relevant_memories error: {e}")
            return None
        if not mems:
            return None
        lines = []
        for m in mems:
            cat = str(m.get("category", "")).strip()
            content = str(m.get("content", "")).strip()
            if not content:
                continue
            lines.append(f"- ({cat}) {content}" if cat else f"- {content}")
        if not lines:
            return None
        content = (
            "Konteks memori pengguna dari sesi sebelumnya (gunakan jika relevan, "
            "jangan sebut bahwa kamu menyimpan ini secara eksplisit):\n" + "\n".join(lines)
        )
        return {"role": "system", "content": content}

    def clear_history(self) -> None:
        self.chat_history.clear()
        logger.info("Chat history dibersihkan.")

    def set_llm_provider(self, provider: str) -> dict[str, object]:
        """Switch active LLM provider ('hybrid', 'gemini', or 'ollama') at runtime."""
        normalized = str(provider or "hybrid").strip().lower()
        if normalized in ("hybrid gemini", "gemini_hybrid"):
            normalized = "hybrid"
        elif normalized in ("local ollama", "local"):
            normalized = "ollama"
        if normalized not in ("hybrid", "gemini", "ollama"):
            logger.warning(f"Unknown LLM provider '{provider}', keeping '{self.llm_provider}'.")
            return self.get_llm_status()

        self.llm_provider = normalized
        if normalized in ("hybrid", "gemini") and self.gemini_client is None:
            if not self.gemini_api_key:
                self.gemini_api_key = _env_key("GEMINI_API_KEY")
            if self.gemini_api_key and _GENAI_AVAILABLE:
                try:
                    self.gemini_client = _genai.Client(api_key=self.gemini_api_key)
                except Exception as exc:  # noqa: BLE001
                    logger.warning(f"Failed to initialize Gemini client on switch: {exc}")
                    self.gemini_client = None

        logger.info(
            f"LLM provider switched to '{self.llm_provider}' "
            f"(gemini_configured={self.gemini_client is not None})."
        )
        return self.get_llm_status()

    def apply_character_persona(
        self,
        system_prompt: str,
        character_name: str = "",
    ) -> None:
        """Terapkan persona karakter aktif ke Gemini + fallback Ollama.

        System prompt profil harus tetap mempertahankan format bilingual
        `[tag] 日本語 || Bahasa Indonesia` dan 15 tag emosi kanonik.
        """
        prompt = str(system_prompt or "").strip()
        if prompt:
            self.system_prompt = prompt
            self.gemini_system_prompt = prompt
            # Prompt profil adalah sumber kebenaran: paksa jalur Ollama memakai
            # system prompt ini (bukan blok SYSTEM Modelfile yang selalu Jane),
            # dan buang riwayat percakapan karakter sebelumnya agar persona
            # lama tidak bocor ke respons karakter baru.
            self.use_modelfile_system = False
            try:
                self.chat_history.clear()
            except Exception:
                pass
        if character_name:
            self.character_name = str(character_name).strip()
        logger.debug(
            "Persona karakter diperbarui: "
            f"name={getattr(self, 'character_name', '')!r} "
            f"prompt_len={len(prompt)}"
        )

    @staticmethod
    def _mask_api_key(key: str) -> str:
        k = str(key or "").strip()
        if not k:
            return ""
        if len(k) <= 10:
            return "*" * len(k)
        return f"{k[:6]}...{k[-4:]}"

    @staticmethod
    def _persist_env_vars(updates: dict[str, str]) -> None:
        env_file = _ENV_PATH
        lines: list[str] = []
        if env_file.exists():
            lines = env_file.read_text(encoding="utf-8").splitlines()

        remaining = dict(updates)
        new_lines: list[str] = []
        for line in lines:
            stripped = line.strip()
            matched_key = None
            if stripped and not stripped.startswith("#") and "=" in stripped:
                k = stripped.split("=", 1)[0].strip()
                if k in remaining:
                    matched_key = k
            if matched_key is not None:
                val = remaining.pop(matched_key)
                new_lines.append(f"{matched_key}={val}")
            else:
                new_lines.append(line)

        for k, val in remaining.items():
            new_lines.append(f"{k}={val}")

        env_file.write_text("\n".join(new_lines).rstrip() + "\n", encoding="utf-8")

    def get_gemini_config(self) -> dict[str, object]:
        """Kembalikan konfigurasi Gemini saat ini (API key disamarkan)."""
        return {
            "has_api_key": bool(self.gemini_api_key),
            "masked_key": self._mask_api_key(self.gemini_api_key),
            "gemini_model": self.gemini_model,
            "gemini_configured": bool(self.gemini_client is not None),
            "provider": self.llm_provider,
        }

    def set_gemini_config(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        persist: bool = True,
    ) -> dict[str, object]:
        """Perbarui API key & model Gemini secara live (dan simpan ke .env)."""
        env_updates: dict[str, str] = {}

        if api_key is not None:
            clean_key = str(api_key).strip()
            self.gemini_api_key = clean_key
            os.environ["GEMINI_API_KEY"] = clean_key
            env_updates["GEMINI_API_KEY"] = clean_key

            if not clean_key:
                self.gemini_client = None
            elif _GENAI_AVAILABLE:
                try:
                    self.gemini_client = _genai.Client(api_key=clean_key)
                except Exception as exc:  # noqa: BLE001
                    logger.warning(f"Gagal inisialisasi Gemini client: {exc}")
                    self.gemini_client = None

        if model is not None and str(model).strip():
            clean_model = str(model).strip()
            self.gemini_model = clean_model
            os.environ["GEMINI_MODEL"] = clean_model
            env_updates["GEMINI_MODEL"] = clean_model

        if persist and env_updates:
            try:
                self._persist_env_vars(env_updates)
            except Exception as exc:  # noqa: BLE001
                logger.warning(f"Gagal menyimpan konfigurasi Gemini ke .env: {exc}")

        logger.info(
            f"Konfigurasi Gemini diperbarui (model={self.gemini_model}, "
            f"configured={self.gemini_client is not None})."
        )
        return self.get_gemini_config()

    def test_gemini_connection(self) -> dict[str, object]:
        """Uji koneksi API key & model Gemini aktif."""
        if not self.gemini_api_key:
            return {"ok": False, "message": "API key belum diisi."}
        if not _GENAI_AVAILABLE or self.gemini_client is None or _genai_types is None:
            return {"ok": False, "message": "Client google-genai tidak tersedia."}
        try:
            resp = self.gemini_client.models.generate_content(
                model=self.gemini_model,
                contents="Balas hanya dengan kata: OK",
                config=_genai_types.GenerateContentConfig(
                    temperature=0.0,
                    max_output_tokens=8,
                ),
            )
            txt = _extract_gemini_text(resp).strip() or "OK"
            return {
                "ok": True,
                "message": f"Terhubung ({self.gemini_model})",
                "reply": txt,
            }
        except Exception as exc:  # noqa: BLE001
            err = str(exc).strip()
            if len(err) > 110:
                err = err[:107] + "..."
            return {"ok": False, "message": err or "Gagal terhubung ke Gemini."}

    def get_llm_status(self) -> dict[str, object]:
        """Return current LLM provider status and active model metadata."""
        gemini_ready = bool(self.gemini_client is not None)
        return {
            "provider": self.llm_provider,
            "gemini_configured": gemini_ready,
            "gemini_model": self.gemini_model,
            "ollama_model": self.model,
            "active_label": (
                "Local Ollama"
                if self.llm_provider == "ollama"
                else ("Hybrid Gemini" if gemini_ready else "Hybrid (Ollama Fallback)")
            ),
        }

    @staticmethod
    def _parse_response(raw_content: str) -> VTuberResponse:
        return parse_tagged_response(raw_content)

    # ------------------------------------------------------------------
    # Utama: chat()
    # ------------------------------------------------------------------

    async def chat(
        self,
        user_text: str,
        language: str = "id",
        images: Optional[list[str]] = None,
    ) -> VTuberResponse:
        if not user_text.strip():
            logger.warning("chat() dipanggil dengan teks kosong.")
            return parse_tagged_response("[pikir] Hmm, kamu tadi mau ngomong sesuatu ya?")

        messages = self.build_messages(user_text)

        payload = {
            "model": self._select_model(images),
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": 0.8,
                "num_predict": 160,
                "repeat_penalty": 1.15,
            },
        }
        if images:
            payload["images"] = list(images)

        logger.debug(
            f"-> Ollama | model={self.model} | "
            f"messages={len(messages)} (system={1 if self._has_custom_system() else 0}, "
            f"history={len(self.chat_history)}, current=1, maxlen={self.max_history})"
        )

        t0 = time.perf_counter()
        try:
            client = self._get_client()
            resp = await client.post("/api/chat", json=payload)
            resp.raise_for_status()
            elapsed_ms = (time.perf_counter() - t0) * 1000.0

        except httpx.ConnectError as e:
            logger.error(f"Koneksi ke Ollama gagal ({self.base_url}): {e}")
            return _next_fallback()

        except httpx.TimeoutException as e:
            logger.error(f"Timeout saat menunggu respons Ollama ({self.timeout}s): {e}")
            return parse_tagged_response(
                "[pikir] Eh bentar ya, pikiranku lagi lemot dikit. [netral] Tanya ulang dong!"
            )

        except httpx.HTTPStatusError as e:
            logger.error(f"Ollama HTTP error {e.response.status_code}: {_safe_response_text(e.response)}")
            return _next_fallback()

        except Exception as e:
            logger.error(f"Error tak terduga saat request Ollama: {e}")
            return _next_fallback()

        try:
            resp_data = resp.json()
            raw_content = resp_data["message"]["content"]
        except (KeyError, ValueError) as e:
            logger.error(f"Struktur respons Ollama tidak dikenali: {e} | resp={resp.text[:200]}")
            return _next_fallback()

        vtuber_resp = self._parse_response(raw_content)

        logger.info(
            f"<- Ollama {elapsed_ms:.0f}ms | "
            f"segmen={len(vtuber_resp.segments)} | "
            f"utama={vtuber_resp.emosi} | "
            f"jawaban='{vtuber_resp.jawaban[:60]}{'...' if len(vtuber_resp.jawaban) > 60 else ''}'"
        )

        self._append_history(user_text, vtuber_resp.raw_text)

        return vtuber_resp

    # ------------------------------------------------------------------
    # Streaming: chat_stream() -> async generator SpeechSegment
    # ------------------------------------------------------------------

    async def chat_stream(
        self,
        user_text: str,
        language: str = "id",
        images: Optional[list[str]] = None,
    ) -> AsyncIterator[SpeechSegment]:
        if not user_text or not user_text.strip():
            logger.warning("chat_stream() dipanggil dengan teks kosong.")
            yield SpeechSegment(emosi="pikir", teks="Hmm, kamu tadi mau ngomong sesuatu ya?")
            return

        # ---- Hybrid: Google AI Studio (Gemini) primary -> Ollama lokal fallback ----
        use_gemini = (
            self.llm_provider in ("hybrid", "gemini")
            and self.gemini_client is not None
            and not images
        )
        if use_gemini:
            yielded_any = False
            try:
                async for seg in self._stream_gemini(user_text):
                    yielded_any = True
                    yield seg
                if yielded_any:
                    return
            except asyncio.CancelledError:
                raise
            except Exception as err:  # noqa: BLE001 - 429/RESOURCE_EXHAUSTED, timeout, offline
                if yielded_any:
                    logger.warning(f"Gemini error setelah segmen pertama ({err}); tidak fallback.")
                    return
                logger.warning(f"Gemini gagal ({err}), fallback ke Ollama lokal...")
            async for seg in self._stream_ollama(user_text, images=images):
                yield seg
            return

        async for seg in self._stream_ollama(user_text, images=images):
            yield seg

    async def _stream_gemini(self, user_text: str) -> AsyncIterator[SpeechSegment]:
        """Streaming Gemini 1-pass bilingual -> `SpeechSegment(teks='jp || id')`."""
        if self.gemini_client is None or _genai_types is None:
            raise RuntimeError("Gemini client tidak tersedia.")

        parser = BilingualSegmentParser()
        contents = self._build_gemini_contents(user_text)
        config = self._build_gemini_config()
        t0 = time.perf_counter()

        stream = await asyncio.wait_for(
            self.gemini_client.aio.models.generate_content_stream(
                model=self.gemini_model,
                contents=contents,
                config=config,
            ),
            timeout=self.gemini_timeout,
        )

        ait = stream.__aiter__()
        first_chunk = True
        emitted_any = False
        repaired_lines: list[str] = []
        while True:
            try:
                if first_chunk:
                    chunk = await asyncio.wait_for(ait.__anext__(), timeout=self.gemini_timeout)
                    first_chunk = False
                else:
                    chunk = await ait.__anext__()
            except StopAsyncIteration:
                break
            piece = _extract_gemini_text(chunk)
            if not piece:
                continue
            for seg in parser.feed(piece):
                seg = await self._ensure_bilingual_segment(seg)
                emitted_any = True
                repaired_lines.append(f"[{seg.emosi}] {seg.teks}")
                yield seg

        for seg in parser.flush():
            seg = await self._ensure_bilingual_segment(seg)
            emitted_any = True
            repaired_lines.append(f"[{seg.emosi}] {seg.teks}")
            yield seg

        raw_text = "\n".join(repaired_lines).strip() or parser.full_raw.strip()
        if not emitted_any or not raw_text:
            raise RuntimeError("Gemini menghasilkan teks kosong.")

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        logger.info(
            f"<- Gemini stream {elapsed_ms:.0f}ms | raw_len={len(raw_text)} | model={self.gemini_model} | "
            f"history={len(self.chat_history)}/{self.max_history}"
        )
        self._append_history(user_text, raw_text)

    async def _ensure_bilingual_segment(self, seg: SpeechSegment) -> SpeechSegment:
        """Pastikan segmen Gemini memiliki terjemahan `|| ID` meski pemisah sempat terlewat."""
        if BILINGUAL_SEPARATOR in seg.teks or not seg.teks.strip():
            return seg
        translated = await self.translate_to_id(seg.teks)
        if translated:
            return SpeechSegment(emosi=seg.emosi, teks=f"{seg.teks} {BILINGUAL_SEPARATOR} {translated}")
        return seg

    async def translate_to_id(self, jp_text: str) -> str:
        """Fallback ringan menerjemahkan kalimat Jepang ke bahasa Indonesia santai via Gemini."""
        clean_jp = str(jp_text or "").strip()
        if not clean_jp or self.gemini_client is None or _genai_types is None:
            return ""
        prompt = (
            "Terjemahkan dialog karakter anime Jepang berikut ke bahasa Indonesia santai "
            "(gaya aku-kamu, natural, tanpa tanda kutip, tanpa penjelasan, hanya hasil terjemahannya):\n"
            f"{clean_jp}"
        )
        try:
            resp = await asyncio.wait_for(
                self.gemini_client.aio.models.generate_content(
                    model=self.gemini_model,
                    contents=prompt,
                    config=_genai_types.GenerateContentConfig(
                        temperature=0.3,
                        max_output_tokens=160,
                        safety_settings=_gemini_safety_settings(),
                    ),
                ),
                timeout=5.0,
            )
            return _clean_side(_extract_gemini_text(resp))
        except Exception as exc:  # noqa: BLE001
            logger.debug(f"Gemini translate_to_id fallback warning: {exc}")
            return ""

    def _build_gemini_config(self):
        return _genai_types.GenerateContentConfig(
            system_instruction=self.gemini_system_prompt,
            temperature=0.8,
            top_p=0.9,
            max_output_tokens=512,
            safety_settings=_gemini_safety_settings(),
        )

    def _build_gemini_contents(self, user_text: str) -> list[dict]:
        contents: list[dict] = []
        for m in self.chat_history:
            role = m.get("role")
            content = (m.get("content") or "").strip()
            if not content:
                continue
            if role == "assistant":
                role = "model"
            elif role != "user":
                continue
            contents.append({"role": role, "parts": [{"text": content}]})
        # Gemini requires the first conversational turn to be `user`.
        while contents and contents[0].get("role") != "user":
            contents.pop(0)
        contents.append({"role": "user", "parts": [{"text": user_text.strip()}]})
        return contents

    async def _stream_ollama(
        self,
        user_text: str,
        images: Optional[list[str]] = None,
    ) -> AsyncIterator[SpeechSegment]:
        """Streaming Ollama lokal; fallback segmen bawaan."""
        messages = self.build_messages(user_text)
        payload = {
            "model": self._select_model(images),
            "messages": messages,
            "stream": True,
            "options": {
                "temperature": 0.8,
                "num_predict": 160,
                "repeat_penalty": 1.15,
            },
        }
        if images:
            payload["images"] = list(images)

        parser = StreamingSegmentParser()
        emitted_any = False
        t0 = time.perf_counter()

        try:
            client = self._get_client()
            async with client.stream("POST", "/api/chat", json=payload) as resp:
                if resp.status_code >= 400:
                    await resp.aread()
                resp.raise_for_status()
                async for line in resp.aiter_lines():
                    if not line:
                        continue
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                    except (ValueError, TypeError):
                        continue
                    if obj.get("done"):
                        break
                    piece = ""
                    msg = obj.get("message")
                    if isinstance(msg, dict):
                        piece = msg.get("content") or ""
                    if not piece:
                        piece = obj.get("response") or ""
                    if not piece:
                        continue
                    for seg in parser.feed(piece):
                        emitted_any = True
                        yield seg
        except httpx.ConnectError as e:
            logger.error(f"Koneksi streaming ke Ollama gagal ({self.base_url}): {e}")
            for seg in _next_fallback().segments:
                yield seg
            return
        except httpx.TimeoutException as e:
            logger.error(f"Timeout streaming Ollama ({self.timeout}s): {e}")
            for seg in parse_tagged_response(
                "[pikir] Eh bentar ya, pikiranku lagi lemot dikit. [netral] Tanya ulang dong!"
            ).segments:
                yield seg
            return
        except httpx.HTTPStatusError as e:
            logger.error(f"Ollama HTTP error {e.response.status_code}: {_safe_response_text(e.response)}")
            if images:
                logger.warning("Model Ollama mungkin tidak mendukung input gambar (vision).")
                yield SpeechSegment(
                    emosi="malu",
                    teks="Maaf, model AI sekarang belum bisa melihat gambar layar. Coba pakai model vision atau jelaskan apa yang terlihat ya!",
                )
                return
            for seg in _next_fallback().segments:
                yield seg
            return
        except asyncio.CancelledError:
            logger.info("chat_stream dibatalkan (interupsi).")
            raise
        except Exception as e:
            logger.error(f"Error tak terduga streaming Ollama: {e}")
            for seg in _next_fallback().segments:
                yield seg
            return

        for seg in parser.flush():
            emitted_any = True
            yield seg

        raw_text = parser.full_raw.strip()

        if not emitted_any or not raw_text:
            logger.warning("Streaming Ollama menghasilkan teks kosong; pakai fallback.")
            for seg in _next_fallback().segments:
                yield seg
            return

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        logger.info(
            f"<- Ollama stream {elapsed_ms:.0f}ms | raw_len={len(raw_text)} | "
            f"history={len(self.chat_history)}/{self.max_history}"
        )
        self._append_history(user_text, raw_text)

    async def _ensure_bilingual_ollama_segment(self, seg: SpeechSegment) -> SpeechSegment:
        """Pastikan segmen dari Ollama memiliki terjemahan `|| ID` via jane-translator."""
        if BILINGUAL_SEPARATOR in seg.teks or not seg.teks.strip():
            return seg
        translated = await self._translate_via_ollama(seg.teks)
        if translated:
            return SpeechSegment(emosi=seg.emosi, teks=f"{seg.teks} {BILINGUAL_SEPARATOR} {translated}")
        return seg

    async def _translate_via_ollama(self, jp_text: str) -> str:
        """Terjemahkan kalimat Jepang ke bahasa Indonesia via model khusus jane-translator."""
        clean_jp = str(jp_text or "").strip()
        if not clean_jp:
            return ""
        trans_model = self.translator_model or "jane-translator"
        messages: list[dict[str, str]] = []
        if trans_model == self.model:
            messages.append(
                {
                    "role": "system",
                    "content": (
                        "Kamu adalah penerjemah dialog karakter anime Jepang ke bahasa Indonesia santai "
                        "(gaya aku-kamu, natural, akrab). Keluarkan HANYA hasil terjemahan bahasa Indonesia "
                        "tanpa tanda kutip, tanpa tag emosi, tanpa romaji, dan tanpa penjelasan."
                    ),
                }
            )
        messages.append({"role": "user", "content": clean_jp})
        payload = {
            "model": trans_model,
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": 0.2,
                "num_predict": 100,
            },
        }
        try:
            client = self._get_client()
            resp = await asyncio.wait_for(client.post("/api/chat", json=payload), timeout=6.0)
            resp.raise_for_status()
            data = resp.json()
            raw_id = ((data.get("message") or {}).get("content") or "").strip()
            return _clean_side(strip_emotion_tags(raw_id))
        except Exception as exc:  # noqa: BLE001
            logger.debug(f"Ollama translate fallback warning: {exc}")
            return ""

    # ------------------------------------------------------------------
    # Convenience: sync wrapper
    # ------------------------------------------------------------------

    def chat_sync(self, user_text: str) -> VTuberResponse:
        return asyncio.run(self._chat_then_close(user_text))

    async def _chat_then_close(self, user_text: str) -> VTuberResponse:
        try:
            return await self.chat(user_text)
        finally:
            await self.close()

    # ------------------------------------------------------------------
    # Status & info
    # ------------------------------------------------------------------

    async def ping(self) -> bool:
        try:
            client = self._get_client()
            resp = await client.get("/api/tags", timeout=5.0)
            return resp.status_code == 200
        except Exception:
            return False

    async def list_models(self) -> list[str]:
        try:
            client = self._get_client()
            resp = await client.get("/api/tags", timeout=5.0)
            resp.raise_for_status()
            data = resp.json()
            return [m["name"] for m in data.get("models", [])]
        except Exception as e:
            logger.error(f"Gagal ambil daftar model Ollama: {e}")
            return []

    def get_history_summary(self) -> str:
        if not self.chat_history:
            return "History kosong."
        lines = [f"  History ({len(self.chat_history)} pesan, max {self.max_history}):"]
        for i, msg in enumerate(self.chat_history):
            role = msg["role"]
            content = msg["content"][:60].replace("\n", " ")
            lines.append(
                f"  [{i:2d}] {role:<10}: {content!r}{'...' if len(msg['content']) > 60 else ''}"
            )
        return "\n".join(lines)

    def __repr__(self) -> str:
        return (
            f"CharacterBrain(model={self.model!r}, "
            f"base_url={self.base_url!r}, "
            f"history={len(self.chat_history)}/{self.max_history})"
        )