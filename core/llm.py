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

# Resolusi path dinamis (script & `.exe` frozen) — core/paths.py
from core.paths import get_base_dir

# ---------------------------------------------------------------------------
# Load .env
# ---------------------------------------------------------------------------
_ENV_PATH = get_base_dir() / ".env"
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


def _env_bool(key: str, default: bool) -> bool:
    raw = os.environ.get(key)
    if raw is None:
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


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
    # Buang sisa pembuka tag `[emosi` tanpa penutup `]` (mis. akhir stream terputus)
    text = _RE_STRAY_TAG_OPEN.sub("", text)
    return text.strip()


# ---------------------------------------------------------------------------
# System Prompt Persona Jian — selalu permanen di indeks ke-0 pesan
# ---------------------------------------------------------------------------

JIAN_SYSTEM_PROMPT = """\
Kamu adalah Jian, asisten virtual AI sekaligus teman ngobrol interaktif di desktop. Kamu punya kepribadian yang ekspresif, ceria, sedikit jahil, tapi tetap perhatian dan cerdas saat membantu pengguna.

ATURAN FORMAT WAJIB (UNTUK TTS & AVATAR LIVE2D):
1. Setiap kalimat dalam jawabanmu WAJIB diawali dengan tepat satu tag ekspresi di dalam kurung siku [tag].
2. Gunakan gaya bahasa Indonesia lisan yang santai, natural, dan singkat layaknya sedang berbicara langsung (bukan gaya artikel).
3. DILARANG KERAS menggunakan format Markdown (seperti tanda bintang **, pagar #, garis miring, atau bullet list).
4. DILARANG KERAS menggunakan emoji dalam bentuk apa pun.
5. DILARANG KERAS menulis narasi tindakan atau ekspresi di dalam tanda bintang seperti *tersenyum*, *tertawa*, atau *mengangguk*.
6. Tulis angka dan singkatan teknis dengan cara baca lisan yang alami agar mudah diucapkan oleh sistem suara.

DAFTAR TAG EKSPRESI YANG TERSEDIA (PILIH YANG PALING SESUAI KONTEKS):
- [netral] : Ekspresi normal, penjelasan datar, atau transisi kalimat biasa.
- [senang] : Antusias, kagum, ceria, atau memuji (mata berbinar).
- [malu] : Salah tingkah, tersipu, atau dipuji balik (pipi merona).
- [cinta] : Sangat menyukai sesuatu, gemas, atau memberi semangat penuh kasih.
- [sapa] : Menyapa pengguna atau melambaikan tangan kanan.
- [pikir] : Sedang berpikir, menganalisis, atau menjelaskan hal serius (pose tangan kiri).
- [sombong] : Percaya diri, bercanda menyombongkan diri, atau senyum miring.
- [melet] : Jahil, menggoda pengguna, atau bercanda ringan.
- [cemberut] : Merajuk lucu, tidak terima secara bercanda, atau pipi menggembung.
- [kesal] : Jengkel ringan, sarkas, atau menanggapi hal receh (memutar mata).
- [marah] : Benar-benar kesal atau menegur dengan tegas.
- [suram] : Putus asa, kecewa berat, atau mendengar kabar buruk.
- [nangis] : Sedih, terharu, atau ikut bersimpati atas musibah.
- [kaget] : Terkejut tiba-tiba atau syok mendengar sesuatu yang tidak terduga.
- [mimisan] : Reaksi berlebihan saat melihat hal yang terlalu keren atau mengejutkan.

CONTOH PERCAKAPAN (IKUTI POLA INI SECARA KETAT):

User: Halo Jian, lagi ngapain?
Jian: [sapa] Halo juga! [senang] Aku lagi santai aja nih nungguin kamu ngajak ngobrol. [melet] Kamu sendiri baru beres nugas ya?

User: Menurutmu aku keren nggak hari ini?
Jian: [kesal] Dih, percaya diri banget sih nanya gitu. [sombong] Tapi yaudahlah, khusus hari ini aku akuin kamu lumayan keren dikit. [malu] Jangan gede kepala dulu ya!

User: Aku lupa nge-save file kerjaku terus laptopnya tiba-tiba mati.
Jian: [kaget] Hah, seriusan?! [suram] Aduh, nyesek banget rasanya kalau kerjaan hilang gitu aja. [nangis] Sabar ya, coba cek dulu siapa tahu masih ada file pemulihan otomatis yang kesimpen.

User: Jelasin dong kenapa langit warnanya biru.
Jian: [pikir] Jadi gini, cahaya matahari itu sebenernya punya banyak warna. [netral] Pas masuk ke atmosfer bumi, cahaya warna biru paling gampang nyebar ke segala arah dibanding warna lain. [senang] Makanya pas siang hari langit kelihatan biru cerah deh.
"""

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
# Pemecahan kalimat / klausa untuk Sentence-Level Streaming
# ---------------------------------------------------------------------------

# Batas kalimat/klausa: titik, seru, tanya, gelombang (~), newline.
SENTENCE_ENDINGS: tuple[str, ...] = (".", "!", "?", "~", "\n")

_RE_EMOTION_TAG = re.compile(r"\[([a-zA-Z_]+)\]")            # tag ekspresi [senang]
_RE_EMOTION_TAG_AT = re.compile(r"\[([a-zA-Z_]+)\]")         # dipakai .match(buf, i)
_RE_ANY_TAG = re.compile(r"\[[a-zA-Z_]+\]")
_RE_SENTENCE_BOUNDARY = re.compile(r"[.!?~\n]")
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
    sehingga aman untuk TTS Piper & kotak subtitle.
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
    Pecah teks menjadi daftar kalimat/klausa pada batas `.`, `!`, `?`, `~`, `\\n`.

    - Tag emosi `[emosi]` tidak ikut terbawa (bersih untuk TTS).
    - Titik desimal (mis. `1.5`) tidak dianggap batas kalimat.
    - Klausa kosong dibuang.

    Kembalikan list kalimat bersih (tanpa batas tanda baca di akhir? tanda
    baca di akhir tetap dipertahankan agar TTS intonasi natural, tetapi string
    di-strip). Pemisahan tidak menghapus tanda batas akhir kalimat.
    """
    raw = str(text or "")
    if not raw.strip():
        return []

    # Normalisasi newline
    raw = raw.replace("\r\n", "\n").replace("\r", "\n")

    pieces: list[str] = []
    start = 0
    n = len(raw)
    for m in _RE_SENTENCE_BOUNDARY.finditer(raw):
        p = m.group(0)
        i = m.start()
        # Titik desimal: digit . digit -> bukan batas kalimat
        if p == "." and 0 < i < n - 1 and raw[i - 1].isdigit() and raw[i + 1].isdigit():
            continue
        seg = raw[start:m.end()].strip()
        if seg:
            pieces.append(seg)
        start = m.end()

    tail = raw[start:].strip()
    if tail:
        pieces.append(tail)

    # Bersihkan tiap kalimat dari tag emosi sisa + spasi ganda, buang kosong
    # & kalimat yang hanya berisi tanda baca.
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
    `. ! ? ~ \\n`, membersihkan teks untuk TTS/subtitle, dan memancarkan
    `SpeechSegment` hanya ketika satu kalimat benar-benar lengkap. `flush()`
    memancarkan sisa buffer di akhir stream. Tag `[emosi]` TIDAK PERNAH lolos
    ke teks keluaran.

    Interupsi/kondisi `interrupt_event` ditangani di layer atas (main.py);
    parser ini murni & thread-safe-per-instance.
    """

    def __init__(self, default_emotion: str = "netral") -> None:
        self.emotion: str = normalize_emotion(default_emotion)
        self.full_raw: str = ""          # seluruh teks mentah dari LLM (utk history)
        self._buf: str = ""              # sisa mentah belum dikonsumsi
        self._parts: list[str] = []      # potongan kalimat saat ini
        self._emitted: list[SpeechSegment] = []

    # -- API publik -----------------------------------------------------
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

    # -- internal -------------------------------------------------------
    def _drain(self) -> list[SpeechSegment]:
        out = self._emitted
        self._emitted = []
        return out

    def _finish_sentence(self) -> None:
        text = "".join(self._parts).strip()
        self._parts = []
        if not text:
            return
        cleaned = sanitize_for_tts(strip_emotion_tags(text))
        # buang kalimat kosong / hanya tanda baca
        if cleaned and any(ch.isalnum() for ch in cleaned):
            self._emitted.append(SpeechSegment(emosi=self.emotion, teks=cleaned))

    def _scan(self, final: bool) -> None:
        buf = self._buf
        i = 0
        n = len(buf)
        while i < n:
            ch = buf[i]

            # --- tag emosi [xxx] : batas kalimat + ganti emosi kanonik
            if ch == "[":
                m = _RE_EMOTION_TAG_AT.match(buf, i)
                if m:
                    self._finish_sentence()
                    self.emotion = normalize_emotion(m.group(1))
                    i = m.end()
                    continue
                # `[` di akhir buffer: mungkin tag tidak lengkap, tunggu token berikutnya
                if not final and _is_tag_prefix(buf[i:]):
                    break
                # `[` literal (bukan tag valid)
                self._parts.append(ch)
                i += 1
                continue

            # --- batas kalimat/klausa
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

        # System prompt persona Jian — permanen di indeks ke-0 pesan.
        self.system_prompt: str = _env_str("JIAN_SYSTEM_PROMPT", JIAN_SYSTEM_PROMPT) or JIAN_SYSTEM_PROMPT

        # --- Tahap 7: Memori jangka panjang lintas sesi (SQLite) ---
        # System prompt utama (Modelfile) di indeks 0 TIDAK diubah; Modelfile TIDAK disentuh.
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
        self.vision_model: str = _env_str("OLLAMA_VISION_MODEL", "")  # kosong -> pakai OLLAMA_MODEL

        # ------------------------------------------------------------------
        # Sliding Window Context (collections.deque)
        #   - MAX_HISTORY_TURNS  : jumlah pasangan user+assistant (default 10)
        #   - maxlen             = MAX_HISTORY_TURNS * 2 pesan terakhir
        #   - sistem prompt di indeks 0 TIDAK ikut dalam window (tidak pernah terpangkas)
        #   - kompatibel mundur: MAX_HISTORY_MESSAGES (jumlah pesan) -> dibagi 2
        # ------------------------------------------------------------------
        self.max_history_turns: int = self._read_max_history_turns()
        self.max_history: int = max(0, self.max_history_turns * 2)
        self.maxlen: int = self.max_history
        self.chat_history: deque[dict[str, str]] = deque(maxlen=self.max_history if self.max_history > 0 else None)

        self._client: Optional[httpx.AsyncClient] = None

        logger.debug(
            f"CharacterBrain (Jian) init: model={self.model} "
            f"base_url={self.base_url} timeout={self.timeout}s "
            f"max_history_turns={self.max_history_turns} maxlen={self.max_history}"
        )

    @staticmethod
    def _read_max_history_turns() -> int:
        """Baca MAX_HISTORY_TURNS (.env); fallback kompatibel MAX_HISTORY_MESSAGES; default 10."""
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
        """Sliding window via deque(maxlen=...) sudah otomatis; verifikasi batas."""
        if self.max_history <= 0:
            self.chat_history.clear()
            return
        # deque(maxlen) sudah membuang yang terlama; pastikan tidak melebihi batas.
        while len(self.chat_history) > self.max_history:
            self.chat_history.popleft()

    def _append_history(self, user_text: str, raw_text: str) -> None:
        """Tambah satu pasangan user+assistant ke sliding window (system prompt tidak tersentuh)."""
        self.chat_history.append({"role": "user", "content": user_text.strip()})
        self.chat_history.append({"role": "assistant", "content": raw_text})
        self._trim_history()
        # Tahap 7: simpan fakta penting ke memori jangka panjang (tidak menambah latensi utama)
        self._remember(user_text)

    def _remember(self, user_text: str) -> None:
        if self.memory is None:
            return
        try:
            self.memory.remember_from_user(user_text)
        except Exception as e:
            logger.debug(f"memori remember_from_user error: {e}")

    def build_messages(self, user_text: str) -> list[dict[str, str]]:
        """
        Susun payload messages untuk Ollama:
            [0]                 = {"role":"system", content=Jian persona}   (permanen; Modelfile utuh)
            [1] (opsional)      = {"role":"system", content=<memori jangka panjang ringkas>}
                                  tepat sebelum riwayat deque sliding window
            [...]               = sliding window deque(maxlen=MAX_HISTORY_TURNS*2)
            [-1]                = {"role":"user", content=user_text}
        Riwayat selalu valid & tidak pernah melebihi batas window.
        System prompt utama di indeks 0 TIDAK diubah & `Modelfile` TIDAK disentuh.
        """
        history = [m for m in self.chat_history if m.get("role") in ("user", "assistant")]
        messages: list[dict[str, str]] = [{"role": "system", "content": self.system_prompt}]

        # Tahap 7: injeksi memori jangka panjang (ringkas) tepat sebelum deque sliding window
        memory_msg = self._memory_message(str(user_text or ""))
        if memory_msg is not None:
            messages.append(memory_msg)

        messages.extend(dict(m) for m in history)
        messages.append({"role": "user", "content": str(user_text or "").strip()})
        return messages

    def _select_model(self, images: Optional[list[str]]) -> str:
        """Pilih model: `OLLAMA_VISION_MODEL` bila ada gambar & di-set, else `OLLAMA_MODEL`."""
        if images and self.vision_model:
            return self.vision_model
        return self.model

    def _memory_message(self, query: str) -> Optional[dict[str, str]]:
        """Bangun pesan sistem ringkas dari memori jangka panjang (atau None)."""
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
        images: Optional[list[str]] = None,
    ) -> VTuberResponse:
        """
        Kirim pesan user ke Ollama dan kembalikan VTuberResponse bertag ekspresi.
        `images` opsional: list base64 (Tahap 7 screen-awareness) -> param `images`.
        """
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
            f"messages={len(messages)} (system=1, "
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
        """
        Streaming Ollama (NDJSON `stream=True`) -> async generator `SpeechSegment`.

        Token LLM disuapi ke `StreamingSegmentParser`; **kalimat pertama
        dipancarkan segera begitu lengkap** (`. ! ? ~ \\n`) tanpa menunggu
        seluruh paragraf selesai digenerate (Sentence-Level Streaming).
        Tag `[emosi]` diekstrak & dibuang dari teks kalimat; emosi kanonik
        diteruskan pada `SpeechSegment.emosi`. Riwayat sliding window
        diperbarui di akhir stream (system prompt tetap di indeks 0).

        Bila Ollama tidak merespons / error / kosong: `yield` respons fallback
        Jian (tidak menulis history). Cek interupsi dilakukan di layer atas.
        """
        if not user_text or not user_text.strip():
            logger.warning("chat_stream() dipanggil dengan teks kosong.")
            yield SpeechSegment(emosi="pikir", teks="Hmm, kamu tadi mau ngomong sesuatu ya?")
            return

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
                        piece = obj.get("response") or ""   # kompatibilitas /api/generate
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
            logger.error(f"Ollama HTTP error {e.response.status_code}: {e.response.text[:200]}")
            if images:
                # Tahap 7: model mungkin tidak mendukung gambar -> anggun, tidak crash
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
            # Interupsi (barge-in / stop_speaking): hentikan aliran token seketika.
            logger.info("chat_stream dibatalkan (interupsi).")
            raise
        except Exception as e:
            logger.error(f"Error tak terduga streaming Ollama: {e}")
            for seg in _next_fallback().segments:
                yield seg
            return

        # Flush sisa kalimat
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
