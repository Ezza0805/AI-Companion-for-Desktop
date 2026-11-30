"""
core/llm.py — CharacterBrain: Modul LLM Karakter VTuber (Jian)
===============================================================
Berkomunikasi ke Ollama di PC Server via httpx.AsyncClient.

Format output Jian:
  Setiap kalimat diawali tag ekspresi dalam kurung siku:
  "[sapa] Halo juga! [senang] Aku lagi santai aja nih. [melet] Kamu baru beres nugas ya?"

Pipeline:
  1. Susun messages = few_shot Jian + sliding_window + pesan user saat ini
  2. Kirim ke Ollama /api/chat (streaming=False)
  3. Parse setiap blok `[tag] kalimat` menjadi daftar `SpeechSegment` (Pydantic)
  4. Sanitasi setiap kalimat agar bersih untuk TTS Piper & avatar Live2D
  5. Update sliding window chat_history

Gunakan (async):
    from core.llm import CharacterBrain
    brain = CharacterBrain()
    response = await brain.chat("Halo Jian, lagi ngapain?")
    for seg in response.segments:
        print(seg.emosi, seg.teks)

Dependensi (install di .venv):
    pip install httpx pydantic python-dotenv loguru
"""

from __future__ import annotations

import asyncio
import os
import re
import time
from pathlib import Path
from typing import Literal, Optional

import httpx
from dotenv import load_dotenv
from loguru import logger
from pydantic import BaseModel, Field, field_validator

# ---------------------------------------------------------------------------
# Load .env
# ---------------------------------------------------------------------------
_ENV_PATH = Path(__file__).resolve().parent.parent / ".env"
load_dotenv(dotenv_path=_ENV_PATH, override=False)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _env_str(key: str, default: str) -> str:
    return os.environ.get(key, default).strip()


def _env_float(key: str, default: float) -> float:
    try:
        return float(os.environ.get(key, default))
    except (ValueError, TypeError):
        return default


def _env_int(key: str, default: int) -> int:
    try:
        return int(os.environ.get(key, default))
    except (ValueError, TypeError):
        return default


# ---------------------------------------------------------------------------
# Daftar 15 Tag Ekspresi Jian & Skema Pydantic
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
# Sanitasi teks untuk TTS (Piper)
# ---------------------------------------------------------------------------

_RE_BINTANG = re.compile(r"\*[^*]*\*")                 # *teks aksi*
_RE_KURUNG_BUKA = re.compile(r"\([^)]*\)")             # (teks dalam kurung)
_RE_STRAY_TAG = re.compile(r"\[[^\]]*\]")              # tag [..] sisa yang tidak ter-parse
_RE_MARKDOWN_H = re.compile(r"^#{1,6}\s+", re.M)       # ## Heading
_RE_MARKDOWN_BULLET = re.compile(r"^\s*[-*+]\s+", re.M)
_RE_MARKDOWN_BOLD = re.compile(r"\*{1,2}([^*]+)\*{1,2}")
_RE_MARKDOWN_CODE = re.compile(r"`[^`]*`")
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
    """Bersihkan kalimat dari narasi *...*, kurung (...), Markdown, emoji, dan tag sisa."""
    text = _RE_BINTANG.sub("", text)
    text = _RE_KURUNG_BUKA.sub("", text)
    text = _RE_STRAY_TAG.sub("", text)
    text = _RE_MARKDOWN_H.sub("", text)
    text = _RE_MARKDOWN_BULLET.sub("", text)
    text = _RE_MARKDOWN_BOLD.sub(r"\1", text)
    text = _RE_MARKDOWN_CODE.sub("", text)
    text = _RE_EMOJI.sub("", text)
    text = text.replace("/", " ").replace("\\", " ")
    text = _RE_MULTI_SPACE.sub(" ", text)
    return text.strip()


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
# Few-Shot Examples — Jian
# ---------------------------------------------------------------------------

_FEW_SHOT_MESSAGES: list[dict[str, str]] = [
    {
        "role": "user",
        "content": "Halo Jian, lagi ngapain?",
    },
    {
        "role": "assistant",
        "content": "[sapa] Halo juga! [senang] Aku lagi santai aja nih nungguin kamu ngajak ngobrol. [melet] Kamu sendiri baru beres nugas ya?",
    },
    {
        "role": "user",
        "content": "Menurutmu aku keren nggak hari ini?",
    },
    {
        "role": "assistant",
        "content": "[kesal] Dih, percaya diri banget sih nanya gitu. [sombong] Tapi yaudahlah, khusus hari ini aku akuin kamu lumayan keren dikit. [malu] Jangan gede kepala dulu ya!",
    },
    {
        "role": "user",
        "content": "Aku lupa nge-save file kerjaku terus laptopnya tiba-tiba mati.",
    },
    {
        "role": "assistant",
        "content": "[kaget] Hah, seriusan?! [suram] Aduh, nyesek banget rasanya kalau kerjaan hilang gitu aja. [nangis] Sabar ya, coba cek dulu siapa tahu masih ada file pemulihan otomatis yang kesimpen.",
    },
    {
        "role": "user",
        "content": "Jelasin dong kenapa langit warnanya biru.",
    },
    {
        "role": "assistant",
        "content": "[pikir] Jadi gini, cahaya matahari itu sebenernya punya banyak warna. [netral] Pas masuk ke atmosfer bumi, cahaya warna biru paling gampang nyebar ke segala arah dibanding warna lain. [senang] Makanya pas siang hari langit kelihatan biru cerah deh.",
    },
]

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

    # Hapus prefiks "Jian:" jika model menirunya dari contoh
    raw_clean_prefix = re.sub(r"^\s*Jian\s*:\s*", "", raw, flags=re.IGNORECASE)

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
# CharacterBrain
# ---------------------------------------------------------------------------

class CharacterBrain:
    """
    Otak karakter VTuber Jian berbasis Ollama LLM.

    Alur chat():
        1. Susun messages = few_shot Jian + sliding_window + pesan user saat ini
        2. POST ke {OLLAMA_BASE_URL}/api/chat
        3. Parse output `[tag] kalimat` ke VTuberResponse berisi daftar SpeechSegment
        4. Update sliding window chat_history
        5. Kembalikan VTuberResponse
    """

    def __init__(self) -> None:
        self.base_url: str = _env_str("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
        self.model: str = _env_str("OLLAMA_MODEL", "vtuber-gemma")
        self.timeout: float = _env_float("LLM_TIMEOUT", 30.0)
        self.max_history: int = _env_int("MAX_HISTORY_MESSAGES", 6)

        self.chat_history: list[dict[str, str]] = []
        self._client: Optional[httpx.AsyncClient] = None

        logger.debug(
            f"CharacterBrain (Jian) init: model={self.model} "
            f"base_url={self.base_url} timeout={self.timeout}s "
            f"max_history={self.max_history}"
        )

    # ------------------------------------------------------------------
    # HTTP client (lazy, shared per instance)
    # ------------------------------------------------------------------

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

    # ------------------------------------------------------------------
    # Sliding window management
    # ------------------------------------------------------------------

    def _trim_history(self) -> None:
        """Pertahankan maksimal max_history pesan terakhir (pasangan user+assistant)."""
        limit = self.max_history if self.max_history % 2 == 0 else self.max_history - 1
        if limit <= 0:
            self.chat_history.clear()
            return
        if len(self.chat_history) > limit:
            self.chat_history = self.chat_history[-limit:]

    def clear_history(self) -> None:
        """Reset memori percakapan."""
        self.chat_history.clear()
        logger.info("Chat history dibersihkan.")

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
    ) -> VTuberResponse:
        """
        Kirim pesan user ke Ollama dan kembalikan VTuberResponse bertag ekspresi.
        """
        if not user_text.strip():
            logger.warning("chat() dipanggil dengan teks kosong.")
            return parse_tagged_response("[pikir] Hmm, kamu tadi mau ngomong sesuatu ya?")

        messages = (
            _FEW_SHOT_MESSAGES
            + self.chat_history
            + [{"role": "user", "content": user_text.strip()}]
        )

        payload = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": 0.8,
                "num_predict": 160,
                "repeat_penalty": 1.15,
            },
        }

        logger.debug(
            f"-> Ollama | model={self.model} | "
            f"messages={len(messages)} (few={len(_FEW_SHOT_MESSAGES)}, "
            f"history={len(self.chat_history)}, current=1)"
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
            logger.error(f"Ollama HTTP error {e.response.status_code}: {e.response.text[:200]}")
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

        self.chat_history.append({"role": "user", "content": user_text.strip()})
        self.chat_history.append({"role": "assistant", "content": vtuber_resp.raw_text})
        self._trim_history()

        return vtuber_resp

    # ------------------------------------------------------------------
    # Convenience: sync wrapper
    # ------------------------------------------------------------------

    def chat_sync(self, user_text: str) -> VTuberResponse:
        """Versi sinkron dari chat() menggunakan asyncio.run()."""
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
        """Cek apakah Ollama service bisa dijangkau."""
        try:
            client = self._get_client()
            resp = await client.get("/api/tags", timeout=5.0)
            return resp.status_code == 200
        except Exception:
            return False

    async def list_models(self) -> list[str]:
        """Ambil daftar model yang tersedia di PC Server Ollama."""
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
        """Ringkasan sliding window history untuk debugging."""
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
            f"CharacterBrain(persona='Jian', model={self.model!r}, "
            f"base_url={self.base_url!r}, "
            f"history={len(self.chat_history)}/{self.max_history})"
        )
