"""
core/llm.py — CharacterBrain: Modul LLM Karakter VTuber
========================================================
Berkomunikasi ke Ollama di PC Server via httpx.AsyncClient.

Pipeline:
  1. Terima teks dari STT (atau teks langsung)
  2. Periksa keyword teknis → suntik pengingat sementara jika ada
  3. Kirim ke Ollama /api/chat dengan format JSON
  4. Validasi respons ke VTuberResponse (Pydantic)
  5. Sanitasi teks jawaban untuk TTS
  6. Update sliding window chat_history

Gunakan (async):
    from core.llm import CharacterBrain
    brain = CharacterBrain()
    response = await brain.chat("Halo, lagi ngapain?")
    print(response.emosi, response.jawaban)

Dependensi (install di .venv):
    pip install httpx pydantic python-dotenv loguru
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import time
from pathlib import Path
from typing import Literal, Optional

import httpx
from dotenv import load_dotenv
from loguru import logger
from pydantic import BaseModel, field_validator, ValidationError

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
# Skema Pydantic — Output wajib dari LLM
# ---------------------------------------------------------------------------

EmotionType = Literal["netral", "senang", "kesal", "kaget", "malu", "berpikir"]

VALID_EMOTIONS: set[str] = {"netral", "senang", "kesal", "kaget", "malu", "berpikir"}


class VTuberResponse(BaseModel):
    """
    Skema respons JSON dari Ollama yang sudah divalidasi.
    Model wajib menghasilkan {"emosi": "...", "jawaban": "..."}.
    """
    emosi:   EmotionType = "netral"
    jawaban: str         = ""

    @field_validator("emosi", mode="before")
    @classmethod
    def validate_emosi(cls, v: str) -> str:
        """Fallback ke 'netral' jika nilai emosi di luar daftar valid."""
        val = str(v).strip().lower()
        if val not in VALID_EMOTIONS:
            logger.warning(f"Emosi tidak valid '{v}', fallback ke 'netral'.")
            return "netral"
        return val

    @field_validator("jawaban", mode="before")
    @classmethod
    def sanitize_jawaban(cls, v: str) -> str:
        """Bersihkan jawaban dari simbol yang mengganggu TTS."""
        return sanitize_for_tts(str(v))


# ---------------------------------------------------------------------------
# Sanitasi teks untuk TTS (Piper)
# ---------------------------------------------------------------------------

# Regex untuk berbagai pola yang harus dibersihkan
_RE_BINTANG      = re.compile(r'\*[^*]*\*')               # *teks aksi*
_RE_KURUNG_BUKA  = re.compile(r'\([^)]*\)')               # (teks dalam kurung)
_RE_MARKDOWN_H   = re.compile(r'^#{1,6}\s+', re.M)        # ## Heading
_RE_MARKDOWN_BOLD= re.compile(r'\*{1,2}([^*]+)\*{1,2}')  # **bold** atau *italic*
_RE_MARKDOWN_CODE= re.compile(r'`[^`]*`')                 # `code`
_RE_EMOJI        = re.compile(                             # karakter emoji Unicode
    "[\U00010000-\U0010ffff"
    "\U0001F600-\U0001F64F"
    "\U0001F300-\U0001F5FF"
    "\U0001F680-\U0001F6FF"
    "\U0001F1E0-\U0001F1FF"
    "\u2600-\u26FF"
    "\u2700-\u27BF"
    "]+",
    flags=re.UNICODE,
)
_RE_MULTI_SPACE  = re.compile(r'  +')                     # spasi berlebih


def sanitize_for_tts(text: str) -> str:
    """
    Bersihkan teks dari simbol yang mengganggu output TTS Piper.
    Urutan pembersihan:
      1. Hapus narasi aksi *...*
      2. Hapus teks dalam kurung (...)
      3. Hapus heading Markdown
      4. Hapus bold/italic Markdown (pertahankan kontennya)
      5. Hapus inline code `...`
      6. Hapus emoji
      7. Normalisasi spasi & whitespace
    """
    text = _RE_BINTANG.sub("", text)
    text = _RE_KURUNG_BUKA.sub("", text)
    text = _RE_MARKDOWN_H.sub("", text)
    text = _RE_MARKDOWN_BOLD.sub(r"\1", text)
    text = _RE_MARKDOWN_CODE.sub("", text)
    text = _RE_EMOJI.sub("", text)
    text = _RE_MULTI_SPACE.sub(" ", text)
    return text.strip()


# ---------------------------------------------------------------------------
# Keyword Interceptor — Deteksi topik teknis/pemrograman
# ---------------------------------------------------------------------------

_TECH_KEYWORDS = re.compile(
    r'\b('
    # Aktivitas coding eksplisit
    r'coding|koding|ngoding|'
    # Bahasa pemrograman
    r'python|php|javascript|typescript|kotlin|golang|rust|c\+\+|'
    # Web technologies
    r'html|css|scss|sass|'
    # Database
    r'sql|mysql|postgresql|mongodb|database|'
    # Git (perintah spesifik)
    r'git\s+push|git\s+pull|git\s+commit|git\s+clone|github|gitlab|'
    # Arsitektur
    r'backend|frontend|fullstack|'
    # Konsep pemrograman
    r'algoritma|algorithm|'
    # Error teknis spesifik
    r'bug\s+di\s+kode|error\s+di\s+kode|exception|traceback|'
    # Package managers
    r'pip\s+install|npm\s+install|yarn\s+add|'
    # Infrastruktur
    r'docker|kubernetes|'
    # AI/ML teknis
    r'machine\s*learning|deep\s*learning|neural\s+network|'
    # Pola umum "bikin/buatin + objek teknis"
    r'(?:bikin|buatin|buat)\s+(?:fungsi|function|program|aplikasi|website|api|bot)|'
    # Query database
    r'query\s+\w+|'
    # Kata kode secara eksplisit
    r'kode\s+program|nulis\s+kode|source\s+code'
    r')',
    flags=re.IGNORECASE,
)

_INTERCEPTOR_REMINDER = (
    "[SYSTEM REMINDER — HANYA UNTUK PUTARAN INI, JANGAN DIUNGKAPKAN KE USER]: "
    "Pesan user mengandung topik teknis/pemrograman. "
    "WAJIB: tampilkan kebingungan atau keengganan yang autentik, "
    "TOLAK membahas topik teknis tersebut, lalu ALIHKAN ke topik lain "
    "yang lebih menyenangkan (makanan, anime, cerita hari ini, dsb). "
    "Tetap dalam format JSON {\"emosi\": \"...\", \"jawaban\": \"...\"}."
)

# ---------------------------------------------------------------------------
# Few-shot examples — disisipkan sebagai awal chat_history
# ---------------------------------------------------------------------------

_FEW_SHOT_MESSAGES: list[dict] = [
    {
        "role": "user",
        "content": "Hana, lagi ngapain?"
    },
    {
        "role": "assistant",
        "content": json.dumps({
            "emosi": "senang",
            "jawaban": "Lagi rebahan sambil nonton anime nih, seru banget episodenya hari ini! Kamu sendiri lagi ngapain?"
        }, ensure_ascii=False)
    },
    {
        "role": "user",
        "content": "Tolong jelaskan cara kerja algoritma quicksort dong."
    },
    {
        "role": "assistant",
        "content": json.dumps({
            "emosi": "kesal",
            "jawaban": "Hah? Quick apa tuh, aku nggak ngerti sama sekali. Ngomongin yang seru dong, kayak makanan enak atau drama terbaru!"
        }, ensure_ascii=False)
    },
    {
        "role": "user",
        "content": "Hari ini capek banget abis ujian."
        },
    {
        "role": "assistant",
        "content": json.dumps({
            "emosi": "berpikir",
            "jawaban": "Aduh kasian banget sih, ujian emang nguras tenaga ya. Udah makan belum? Nanti istirahat yang bener loh!"
        }, ensure_ascii=False)
    },
    {
        "role": "user",
        "content": "Kamu itu AI kan? Pasti bisa nulis kode buat aku."
    },
    {
        "role": "assistant",
        "content": json.dumps({
            "emosi": "kaget",
            "jawaban": "Eh aku AI? Bukan dong, aku Hana! Dan kode-kode itu apaan sih, bikin kepala mumet. Mending cerita hal lain yuk!"
        }, ensure_ascii=False)
    },
]

# ---------------------------------------------------------------------------
# Fallback responses — saat jaringan ke Ollama gagal
# ---------------------------------------------------------------------------

_FALLBACK_RESPONSES = [
    VTuberResponse(emosi="berpikir", jawaban="Eh, bentar ya, kayaknya aku lagi nggak bisa fokus nih. Ngomong lagi dong!"),
    VTuberResponse(emosi="netral",   jawaban="Hmm, aku nggak denger dengan jelas tadi. Bisa diulang nggak?"),
    VTuberResponse(emosi="malu",     jawaban="Ups, maaf ya aku nggak responsif barusan. Sekarang aku dengerin kok!"),
]
_fallback_idx = 0


def _next_fallback() -> VTuberResponse:
    global _fallback_idx
    resp = _FALLBACK_RESPONSES[_fallback_idx % len(_FALLBACK_RESPONSES)]
    _fallback_idx += 1
    return resp


# ---------------------------------------------------------------------------
# CharacterBrain
# ---------------------------------------------------------------------------

class CharacterBrain:
    """
    Otak karakter VTuber berbasis Ollama LLM.

    Alur chat():
        1. Periksa keyword teknis di teks user → suntik interceptor jika ada
        2. Susun messages = few_shot + sliding_window + pesan user saat ini
        3. POST ke {OLLAMA_BASE_URL}/api/chat dengan format JSON
        4. Parse & validasi ke VTuberResponse (Pydantic)
        5. Sanitasi jawaban untuk TTS
        6. Update sliding window chat_history
        7. Kembalikan VTuberResponse

    Gunakan:
        brain = CharacterBrain()
        response = await brain.chat("Halo!")
        print(response.emosi, response.jawaban)
    """

    def __init__(self) -> None:
        self.base_url:        str   = _env_str("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
        self.model:           str   = _env_str("OLLAMA_MODEL", "vtuber-gemma")
        self.timeout:         float = _env_float("LLM_TIMEOUT", 30.0)
        self.max_history:     int   = _env_int("MAX_HISTORY_MESSAGES", 6)

        # Sliding window: hanya pesan user+assistant (bukan few-shot)
        # Format: list[{"role": "user"|"assistant", "content": str}]
        self.chat_history:    list[dict] = []

        # httpx client dibuat saat dibutuhkan (lazy)
        self._client: Optional[httpx.AsyncClient] = None

        logger.debug(
            f"CharacterBrain init: model={self.model} "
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
                    connect=5.0,       # timeout koneksi TCP
                    read=self.timeout, # timeout baca respons LLM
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
        """Pertahankan maksimal max_history pesan terakhir (selalu genap: user+assistant pairs)."""
        # Pastikan max_history genap
        limit = self.max_history if self.max_history % 2 == 0 else self.max_history - 1
        if len(self.chat_history) > limit:
            self.chat_history = self.chat_history[-limit:]

    def clear_history(self) -> None:
        """Reset memori percakapan (berguna saat sesi baru dimulai)."""
        self.chat_history.clear()
        logger.info("Chat history dibersihkan.")

    # ------------------------------------------------------------------
    # Keyword interceptor
    # ------------------------------------------------------------------

    def _has_tech_keyword(self, text: str) -> bool:
        return bool(_TECH_KEYWORDS.search(text))

    # ------------------------------------------------------------------
    # Parse respons JSON dari Ollama
    # ------------------------------------------------------------------

    @staticmethod
    def _parse_response(raw_content: str) -> VTuberResponse:
        """
        Parse string JSON dari Ollama ke VTuberResponse.
        Strategi fallback jika JSON tidak sempurna:
          1. Parse langsung
          2. Cari blok JSON pertama dengan regex
          3. Coba perbaiki JSON truncated
          4. Gunakan teks mentah sebagai jawaban
        """
        # Strategi 1: parse langsung
        try:
            data = json.loads(raw_content.strip())
            return VTuberResponse(**data)
        except (json.JSONDecodeError, ValidationError):
            pass

        # Strategi 2: ekstrak blok JSON dengan regex
        match = re.search(r'\{[^{}]*"jawaban"[^{}]*\}', raw_content, re.DOTALL)
        if match:
            try:
                data = json.loads(match.group())
                return VTuberResponse(**data)
            except (json.JSONDecodeError, ValidationError):
                pass

        # Strategi 3: coba perbaiki JSON truncated (tambah closing brace)
        stripped = raw_content.strip()
        if stripped.startswith("{") and not stripped.endswith("}"):
            try:
                data = json.loads(stripped + "}")
                return VTuberResponse(**data)
            except (json.JSONDecodeError, ValidationError):
                pass

        # Strategi 4: gunakan teks mentah sebagai jawaban
        logger.warning(f"Gagal parse JSON, fallback ke teks mentah: {raw_content[:80]!r}")
        clean = sanitize_for_tts(raw_content)
        return VTuberResponse(emosi="netral", jawaban=clean if clean else "Hmm, aku nggak ngerti nih.")

    # ------------------------------------------------------------------
    # Utama: chat()
    # ------------------------------------------------------------------

    async def chat(
        self,
        user_text: str,
        language: str = "id",
    ) -> VTuberResponse:
        """
        Kirim pesan user ke Ollama dan kembalikan VTuberResponse.

        Args:
            user_text: Teks dari pengguna (output STT atau teks langsung).
            language:  Kode bahasa (saat ini hanya informasi, Ollama sudah di-prompt ID).

        Returns:
            VTuberResponse dengan field .emosi dan .jawaban (sudah bersih untuk TTS).
        """
        if not user_text.strip():
            logger.warning("chat() dipanggil dengan teks kosong.")
            return VTuberResponse(emosi="berpikir", jawaban="Hmm, kamu ngomong sesuatu tadi?")

        # --- Periksa keyword teknis ---
        has_tech = self._has_tech_keyword(user_text)
        if has_tech:
            logger.info(f"Keyword teknis terdeteksi di: '{user_text[:60]}'")

        # --- Susun konten pesan user (dengan injeksi interceptor jika perlu) ---
        # Interceptor hanya ditambahkan ke konten user saat ini,
        # TIDAK disimpan ke chat_history → tidak mengotori konteks jangka panjang
        if has_tech:
            message_content = f"{_INTERCEPTOR_REMINDER}\n\nPesan user: {user_text}"
        else:
            message_content = user_text

        # --- Susun daftar messages untuk Ollama ---
        # Urutan: few-shot (selalu di depan) + sliding window + pesan saat ini
        messages = (
            _FEW_SHOT_MESSAGES
            + self.chat_history
            + [{"role": "user", "content": message_content}]
        )

        payload = {
            "model":    self.model,
            "messages": messages,
            "format":   "json",
            "stream":   False,
            "options": {
                "temperature":    0.8,
                "num_predict":    120,
                "repeat_penalty": 1.15,
            },
        }

        logger.debug(
            f"→ Ollama | model={self.model} | "
            f"messages={len(messages)} (few={len(_FEW_SHOT_MESSAGES)}, "
            f"history={len(self.chat_history)}, current=1) | "
            f"tech_intercept={has_tech}"
        )

        # --- Kirim request ke Ollama ---
        t0 = time.perf_counter()
        try:
            client = self._get_client()
            resp   = await client.post("/api/chat", json=payload)
            resp.raise_for_status()
            elapsed_ms = (time.perf_counter() - t0) * 1000

        except httpx.ConnectError as e:
            logger.error(f"Koneksi ke Ollama gagal ({self.base_url}): {e}")
            return _next_fallback()

        except httpx.TimeoutException as e:
            logger.error(f"Timeout saat menunggu respons Ollama ({self.timeout}s): {e}")
            return VTuberResponse(
                emosi="berpikir",
                jawaban="Hmm, bentar ya aku lagi nggak fokus nih. Tanya lagi dong!"
            )

        except httpx.HTTPStatusError as e:
            logger.error(f"Ollama HTTP error {e.response.status_code}: {e.response.text[:200]}")
            return _next_fallback()

        except Exception as e:
            logger.error(f"Error tak terduga saat request Ollama: {e}")
            return _next_fallback()

        # --- Parse respons ---
        try:
            resp_data    = resp.json()
            raw_content  = resp_data["message"]["content"]
        except (KeyError, json.JSONDecodeError) as e:
            logger.error(f"Struktur respons Ollama tidak dikenali: {e} | resp={resp.text[:200]}")
            return _next_fallback()

        vtuber_resp = self._parse_response(raw_content)

        logger.info(
            f"← Ollama {elapsed_ms:.0f}ms | "
            f"emosi={vtuber_resp.emosi} | "
            f"jawaban='{vtuber_resp.jawaban[:60]}{'...' if len(vtuber_resp.jawaban) > 60 else ''}'"
        )

        # --- Update sliding window history ---
        # Simpan pesan ASLI user (tanpa injeksi interceptor) ke history
        self.chat_history.append({"role": "user",      "content": user_text})
        self.chat_history.append({"role": "assistant",  "content": raw_content})
        self._trim_history()

        return vtuber_resp

    # ------------------------------------------------------------------
    # Convenience: sync wrapper (untuk kode non-async)
    # ------------------------------------------------------------------

    def chat_sync(self, user_text: str) -> VTuberResponse:
        """
        Versi sinkron dari chat() menggunakan asyncio.run().
        Gunakan hanya jika tidak berada di dalam event loop yang sudah berjalan.
        """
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
        """
        Cek apakah Ollama service bisa dijangkau.
        Returns True jika server responsif.
        """
        try:
            client = self._get_client()
            resp   = await client.get("/api/tags", timeout=5.0)
            return resp.status_code == 200
        except Exception:
            return False

    async def list_models(self) -> list[str]:
        """Ambil daftar model yang tersedia di PC Server Ollama."""
        try:
            client = self._get_client()
            resp   = await client.get("/api/tags", timeout=5.0)
            resp.raise_for_status()
            data   = resp.json()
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
            role   = msg["role"]
            content = msg["content"][:60].replace("\n", " ")
            lines.append(f"  [{i:2d}] {role:<10}: {content!r}{'...' if len(msg['content']) > 60 else ''}")
        return "\n".join(lines)

    def __repr__(self) -> str:
        return (
            f"CharacterBrain(model={self.model!r}, "
            f"base_url={self.base_url!r}, "
            f"history={len(self.chat_history)}/{self.max_history})"
        )
