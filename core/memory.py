"""
core/memory.py — Memori Jangka Panjang Lintas Sesi (SQLite) — Tahap 7
=====================================================================
Melengkapi sliding-window dalam sesi dengan penyimpanan memori persisten
lokal berbasis SQLite.

Database: `get_base_dir() / "data" / "companion_memory.db"`
Tabel:    `memories (id INTEGER PRIMARY KEY AUTOINCREMENT,
                     category TEXT NOT NULL,
                     content  TEXT NOT NULL,
                     updated_at TEXT NOT NULL)`

Metode:
  - `add_or_update_memory(category, content)`
  - `get_relevant_memories(query, limit=6)`
  - `get_all_memories()`
  - `clear_memories()`

Deteksi otomatis fakta penting dari input pengguna (nama, hobi, preferensi,
jadwal, fakta personal) melalui `extract_facts(text)` — ekstraksi berbasis
aturan ringan (tanpa menambah latensi respons utama). `remember_from_user`
menyimpannya. Memory di-*inject* terpisah oleh `core.llm.CharacterBrain`
sebagai pesan sistem ringkas tepat sebelum riwayat `deque` sliding window
(system prompt utama dari `Modelfile` di indeks 0 TIDAK diubah; `Modelfile`
tidak disentuh).

Gunakan:
    mem = CompanionMemory()
    mem.add_or_update_memory("name", "Budi")
    print(mem.get_relevant_memories("siapa nama aku", limit=6))
    print(mem.get_all_memories())
    mem.clear_memories()
"""

from __future__ import annotations

import os
import re
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from loguru import logger

from core.paths import get_base_dir

DB_FILENAME = "companion_memory.db"
DATA_DIRNAME = "data"

# Kategori memori kanonik ringan
CATEGORY_NAME = "name"
CATEGORY_HOBBY = "hobi"
CATEGORY_PREFERENCE = "preferensi"
CATEGORY_SCHEDULE = "jadwal"
CATEGORY_FACT = "fact"

# Kategori "tunggal" (satu nilai) yang menggantikan memori sebelumnya
SINGLETON_CATEGORIES = {
    "name", "nama", "nama_pengguna", "username", "user",
    "usia", "age", "birthday", "ulang_tahun",
    "job", "pekerjaan", "occupation", "profesi",
    "location", "lokasi", "kota", "city",
    "schedule", "jadwal",
}


def _utcnow_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", str(s or "").strip())


# ---------------------------------------------------------------------------
# Ekstraksi berbasis aturan ringan — deteksi fakta penting
# ---------------------------------------------------------------------------

# (category, regex). Grup 1 = konten memori. Regex case-insensitive.
_FACT_PATTERNS: list[tuple[str, re.Pattern]] = [
    # nama pengguna
    (CATEGORY_NAME, re.compile(r"\b(?:nama\s*(?:saya|aku|ku)|namaku|nama\s+ku|my\s+name\s+is|call\s+me|panggil\s+(?:saya|aku|ku))\s+(?:adalah\s+)?([A-Za-z][\w .'-]{1,40})", re.I)),
    (CATEGORY_NAME, re.compile(r"\b(?:aku|saya)\s+(?:namanya|namaku)\s+([A-Za-z][\w .'-]{1,40})", re.I)),
    # hobi
    (CATEGORY_HOBBY, re.compile(r"\b(?:hobi(?:ku|nya)?|hobby)\s+(?:saya|aku|ku|is|adalah)?\s*(?:adalah\s+)?([A-Za-z][\w ,&-]{1,50})", re.I)),
    (CATEGORY_HOBBY, re.compile(r"\b(?:saya|aku|ku)\s+(?:suka|senang)\s+([A-Za-z][\w ,&-]{1,50})", re.I)),
    (CATEGORY_HOBBY, re.compile(r"\bi\s+(?:like|love|enjoy)\s+([A-Za-z][\w ,&-]{1,50})", re.I)),
    # preferensi
    (CATEGORY_PREFERENCE, re.compile(r"\b(?:saya|aku|ku)\s+(?:lebih\s+suka|paling\s+suka|favorit(?:nya)?|favorite)\s+([A-Za-z][\w ,&-]{1,50})", re.I)),
    (CATEGORY_PREFERENCE, re.compile(r"\b(?:favorite|favorit)\s+(?:saya|aku|ku)?\s*(?:adalah\s+)?([A-Za-z][\w ,&-]{1,50})", re.I)),
    (CATEGORY_PREFERENCE, re.compile(r"\bi\s+prefer\s+([A-Za-z][\w ,&-]{1,50})", re.I)),
    # jadwal
    (CATEGORY_SCHEDULE, re.compile(r"\b(?:jadwal(?:ku|nya)?|schedule)\s+(?:saya|aku|ku)?\s*(?:adalah\s+|:)?\s*([A-Za-z0-9][\w ,:.-]{1,60})", re.I)),
    (CATEGORY_SCHEDULE, re.compile(r"\b(?:saya|aku|ku)\s+(?:punya|ada)\s+(?:jadwal|meeting|rapat|kelas|kuliah)\s+([A-Za-z0-9][\w ,:.-]{1,60})", re.I)),
    (CATEGORY_SCHEDULE, re.compile(r"\b(?:meeting|rapat|kelas|kuliah)\s+(?:saya|aku|ku)?\s*(?:jam\s+)?([0-9]{1,2}(?::[0-9]{2})?\s*(?:am|pm|pagi|siang|sore|malam)?)", re.I)),
    (CATEGORY_SCHEDULE, re.compile(r"\b(?:setiap|every)\s+(hari|senin|selasa|rabu|kamis|jumat|jum'at|sabtu|minggu|weekend|weekday|[a-z]+)\b([^.!?]{0,40})", re.I)),
    # fakta personal
    (CATEGORY_FACT, re.compile(r"\b(?:saya|aku|ku)\s+(?:tinggal\s+di|kerja\s+di|bekerja\s+di|kuliah\s+di|sekolah\s+di)\s+([A-Za-z][\w ,&-]{1,50})", re.I)),
    (CATEGORY_FACT, re.compile(r"\b(?:saya|aku|ku)\s+(?:umur|berusia|usia)\s+([0-9]{1,3})", re.I)),
    (CATEGORY_FACT, re.compile(r"\bi\s+(?:live\s+in|work\s+at|work\s+for)\s+([A-Za-z][\w ,&-]{1,50})", re.I)),
    (CATEGORY_FACT, re.compile(r"\bmy\s+(?:age|birthday)\s+is\s+([\w ,-]{1,40})", re.I)),
]

# kata penutup yang sering ikut ter-capture; dipangkas
_TRAILING_CUT = re.compile(r"\s+(?:dan|atau|tapi|yang|di|ke|dari|nih|ya|kok|sih|aja|juga|please|thanks|dong)\b.*$", re.I)
_SENT_END = re.compile(r"[.!?~\n].*$", re.S)


def _clean_capture(raw: str) -> str:
    s = _norm(raw)
    s = _SENT_END.sub("", s)
    s = _TRAILING_CUT.sub("", s)
    s = s.strip(" ,.;:-")
    return s.strip()


def extract_facts(text: str) -> list[tuple[str, str]]:
    """
    Ekstraksi berbasis aturan ringan fakta penting dari input pengguna.
    Kembalikan list `(category, content)`. Aman untuk teks apa pun.
    """
    raw = _norm(text)
    if not raw:
        return []
    found: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for category, pattern in _FACT_PATTERNS:
        for m in pattern.finditer(raw):
            try:
                cap = _clean_capture(m.group(1))
            except (IndexError, TypeError):
                continue
            # jadwal kategori `setiap...` gabung group(1)+group(2)
            if category == CATEGORY_SCHEDULE and m.lastindex and m.lastindex >= 2:
                cap = _clean_capture((m.group(1) or "") + (m.group(2) or ""))
            if not cap or len(cap) < 2:
                continue
            # buang capture yang terlalu panjang / kalimat penuh
            if len(cap) > 80:
                cap = cap[:80].rsplit(" ", 1)[0].strip()
            key = (category, cap.lower())
            if key in seen:
                continue
            seen.add(key)
            found.append((category, cap))
    return found


# ---------------------------------------------------------------------------
# CompanionMemory — SQLite
# ---------------------------------------------------------------------------

class CompanionMemory:
    """Penyimpanan memori persisten SQLite."""

    def __init__(self, db_path: Optional[str | os.PathLike] = None, enabled: bool = True) -> None:
        self.enabled = bool(enabled)
        if db_path is not None:
            self.db_path = Path(db_path)
        else:
            self.db_path = get_base_dir() / DATA_DIRNAME / DB_FILENAME
        self._lock = threading.RLock()
        if self.enabled:
            try:
                self.db_path.parent.mkdir(parents=True, exist_ok=True)
                self._init_db()
            except Exception as e:
                logger.warning(f"Memori SQLite gagal inisialisasi ({self.db_path}): {e}; memori dinonaktifkan.")
                self.enabled = False

    # ------------------------------------------------------------------

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        return conn

    def _init_db(self) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS memories (
                    id         INTEGER PRIMARY KEY AUTOINCREMENT,
                    category   TEXT NOT NULL,
                    content    TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.execute("CREATE INDEX IF NOT EXISTS idx_mem_category ON memories(category);")
            conn.commit()

    # ------------------------------------------------------------------

    def add_or_update_memory(self, category: str, content: str) -> Optional[int]:
        """
        Tambah memori baru atau perbarui memori yang sudah ada.
        - exact duplicate (kategori + konten sama, case-insensitive) -> refresh `updated_at`.
        - kategori singleton (name/jadwal/...) -> ganti memori sebelumnya di kategori itu.
        Kembalikan `id` baris; None bila memori nonaktif / konten kosong.
        """
        if not self.enabled:
            return None
        category = _norm(category) or CATEGORY_FACT
        content = _norm(content)
        if not content:
            return None
        ts = _utcnow_iso()
        cat_key = category.lower()
        singleton = cat_key in SINGLETON_CATEGORIES

        with self._lock, self._connect() as conn:
            # exact duplicate -> update timestamp
            row = conn.execute(
                "SELECT id FROM memories WHERE lower(category)=lower(?) AND lower(content)=lower(?) LIMIT 1",
                (category, content),
            ).fetchone()
            if row is not None:
                conn.execute("UPDATE memories SET updated_at=? WHERE id=?", (ts, row["id"]))
                conn.commit()
                return int(row["id"])

            if singleton:
                conn.execute("DELETE FROM memories WHERE lower(category)=lower(?)", (category,))

            cur = conn.execute(
                "INSERT INTO memories(category, content, updated_at) VALUES (?, ?, ?)",
                (category, content, ts),
            )
            conn.commit()
            return int(cur.lastrowid) if cur.lastrowid is not None else None

    def get_relevant_memories(self, query: str, limit: int = 6) -> list[dict]:
        """
        Ambil memori paling relevan terhadap `query`. Skor = jumlah token query
        yang cocok (kategori + konten), lalu `updated_at` terbaru. Kembalikan
        list `(id, category, content, updated_at)`. Bila tak ada yang cocok,
        kembalikan `limit` memori terbaru.
        """
        if not self.enabled:
            return []
        try:
            limit = max(0, int(limit))
        except (ValueError, TypeError):
            limit = 6
        if limit == 0:
            return []

        tokens = [t for t in re.findall(r"\w+", str(query or "").lower()) if len(t) > 1]

        with self._lock, self._connect() as conn:
            rows = [dict(r) for r in conn.execute(
                "SELECT id, category, content, updated_at FROM memories ORDER BY updated_at DESC"
            ).fetchall()]

        if not rows:
            return []

        if not tokens:
            return rows[:limit]

        def score(row: dict) -> tuple[int, str]:
            hay = f"{row['category']} {row['content']}".lower()
            s = sum(1 for t in tokens if t in hay)
            return (s, row.get("updated_at", ""))

        ranked = sorted(rows, key=score, reverse=True)
        top = [r for r in ranked if score(r)[0] > 0]
        if not top:
            top = ranked  # fallback: terbaru
        return top[:limit]

    def get_all_memories(self) -> list[dict]:
        """Semua memori, terbaru dulu."""
        if not self.enabled:
            return []
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT id, category, content, updated_at FROM memories ORDER BY updated_at DESC, id DESC"
            ).fetchall()
        return [dict(r) for r in rows]

    def clear_memories(self) -> None:
        """Hapus semua memori."""
        if not self.enabled:
            return
        with self._lock, self._connect() as conn:
            conn.execute("DELETE FROM memories;")
            conn.commit()

    def count(self) -> int:
        if not self.enabled:
            return 0
        with self._lock, self._connect() as conn:
            return int(conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0])

    # ------------------------------------------------------------------

    def remember_from_user(self, text: str) -> list[tuple[str, str]]:
        """
        Deteksi fakta penting dari input pengguna & simpan (rule-based).
        Kembalikan list `(category, content)` yang disimpan. Tidak menambah
        latensi respons utama (SQLite lokal, cepat).
        """
        if not self.enabled:
            return []
        facts = extract_facts(text)
        saved: list[tuple[str, str]] = []
        for category, content in facts:
            try:
                self.add_or_update_memory(category, content)
                saved.append((category, content))
            except Exception as e:
                logger.debug(f"gagal simpan memori {category!r}: {e}")
        return saved


# Alias nama kelas
MemoryStore = CompanionMemory
