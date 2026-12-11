from __future__ import annotations

import io
import json
import subprocess
import sys
import urllib.request
import wave
from pathlib import Path
from typing import Optional

from loguru import logger

MODELS_DIR = Path("models/piper")
STATE_FILE = MODELS_DIR / "piper_state.json"

PRESET_CATALOG = {
    "kokoro-jp-alpha": {
        "id": "kokoro-jp-alpha",
        "label": "JP Anime — Kokoro ONNX (jf_alpha, ~88MB)",
        "lang": "ja",
        "engine": "kokoro",
        "voice": "jf_alpha",
        "files": {
            "kokoro-v1.0.int8.onnx": "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/kokoro-v1.0.int8.onnx",
            "voices-v1.0.bin": "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/voices-v1.0.bin",
        },
    },
    "kokoro-jp-gongitsune": {
        "id": "kokoro-jp-gongitsune",
        "label": "JP Soft — Kokoro ONNX (jf_gongitsune, ~88MB)",
        "lang": "ja",
        "engine": "kokoro",
        "voice": "jf_gongitsune",
        "files": {
            "kokoro-v1.0.int8.onnx": "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/kokoro-v1.0.int8.onnx",
            "voices-v1.0.bin": "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/voices-v1.0.bin",
        },
    },
    "piper-id-medium": {
        "id": "piper-id-medium",
        "label": "ID — Piper Resmi (id_ID-news_tts, ~63MB)",
        "lang": "id",
        "engine": "piper",
        "voice": "id_ID-news_tts-medium.onnx",
        "files": {
            "id_ID-news_tts-medium.onnx": "https://huggingface.co/rhasspy/piper-voices/resolve/main/id/id_ID/news_tts/medium/id_ID-news_tts-medium.onnx",
            "id_ID-news_tts-medium.onnx.json": "https://huggingface.co/rhasspy/piper-voices/resolve/main/id/id_ID/news_tts/medium/id_ID-news_tts-medium.onnx.json",
        },
    },
}



_KANA_TO_IPA = {
    "あ": "a", "い": "i", "う": "ɯ", "え": "e", "お": "o",
    "か": "ka", "き": "kʲi", "く": "kɯ", "け": "ke", "こ": "ko",
    "が": "ɡa", "ぎ": "ɡʲi", "ぐ": "ɡɯ", "げ": "ɡe", "ご": "ɡo",
    "さ": "sa", "し": "ɕi", "す": "sɯ", "せ": "se", "そ": "so",
    "ざ": "za", "じ": "ʑi", "ず": "zɯ", "ぜ": "ze", "ぞ": "zo",
    "た": "ta", "ち": "tɕi", "つ": "tsɯ", "て": "te", "と": "to",
    "だ": "da", "ぢ": "ʑi", "づ": "zɯ", "で": "de", "ど": "do",
    "な": "na", "に": "ɲi", "ぬ": "nɯ", "ね": "ne", "の": "no",
    "は": "ha", "ひ": "çi", "ふ": "ɸɯ", "へ": "he", "ほ": "ho",
    "ば": "ba", "び": "bʲi", "ぶ": "bɯ", "べ": "be", "ぼ": "bo",
    "ぱ": "pa", "ぴ": "pʲi", "ぷ": "pɯ", "ぺ": "pe", "ぽ": "po",
    "ま": "ma", "み": "mʲi", "む": "mɯ", "め": "me", "も": "mo",
    "や": "ja", "ゆ": "jɯ", "よ": "jo",
    "ら": "ɾa", "り": "ɾʲi", "る": "ɾɯ", "れ": "ɾe", "ろ": "ɾo",
    "わ": "wa", "を": "o", "ん": "ɴ",
    "きゃ": "kʲa", "きゅ": "kʲɯ", "きょ": "kʲo",
    "ぎゃ": "ɡʲa", "ぎゅ": "ɡʲɯ", "ぎょ": "ɡʲo",
    "しゃ": "ɕa", "しゅ": "ɕɯ", "しょ": "ɕo",
    "じゃ": "ʑa", "じゅ": "ʑɯ", "じょ": "ʑo",
    "ちゃ": "tɕa", "ちゅ": "tɕɯ", "ちょ": "tɕo",
    "にゃ": "ɲa", "にゅ": "ɲɯ", "にょ": "ɲo",
    "ひゃ": "ça", "ひゅ": "çɯ", "ひょ": "ço",
    "びゃ": "bʲa", "びゅ": "bʲɯ", "びょ": "bʲo",
    "ぴゃ": "pʲa", "ぴゅ": "pʲɯ", "ぴょ": "pʲo",
    "みゃ": "mʲa", "みゅ": "mʲɯ", "みょ": "mʲo",
    "りゃ": "ɾʲa", "りゅ": "ɾʲɯ", "りょ": "ɾʲo",
    "ぁ": "a", "ぃ": "i", "ぅ": "ɯ", "ぇ": "e", "ぉ": "o",
    "ゃ": "ja", "ゅ": "jɯ", "ょ": "jo",
    "、": ",", "。": ".", "！": "!", "？": "?", " ": " ",
}

def _jp_to_kokoro_phonemes(text: str) -> str:
    # Ubah Katakana ke Hiragana dulu
    hira = "".join(
        chr(ord(ch) - 0x60) if 0x30A1 <= ord(ch) <= 0x30F6 else ch
        for ch in text
    )
    out = []
    i = 0
    n = len(hira)
    while i < n:
        pair = hira[i:i+2]
        if pair in _KANA_TO_IPA:
            out.append(_KANA_TO_IPA[pair])
            i += 2
            continue
        ch = hira[i]
        if ch in ("っ", "ッ"):
            out.append("ʔ")
        elif ch == "ー" and out:
            out.append("ː")
        elif ch in _KANA_TO_IPA:
            out.append(_KANA_TO_IPA[ch])
        elif ch.isascii():
            out.append(ch)
        i += 1
    return "".join(out) or text


class LocalOnnxTTSManager:
    """Manajer TTS ringan berbasis ONNX Runtime CPU (folder utama: model/piper)."""

    def __init__(self) -> None:
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        self.selected_model: str = ""
        self._piper_voice = None
        self._piper_loaded_path: str = ""
        self._kokoro = None
        self._load_state()

        # Jika belum ada pilihan tersimpan, otomatis pilih file .onnx lokal di model/piper jika ada
        if not self.selected_model or not self.is_preset_ready(self.selected_model):
            local_files = self.scan_local_onnx()
            if local_files:
                self.selected_model = local_files[0]["id"]
                self._save_state()
            elif not self.selected_model:
                self.selected_model = "kokoro-jp-alpha"

    def _load_state(self) -> None:
        if STATE_FILE.exists():
            try:
                data = json.loads(STATE_FILE.read_text(encoding="utf-8"))
                if data.get("selected_model"):
                    self.selected_model = str(data["selected_model"])
            except Exception:
                pass

    def _save_state(self) -> None:
        try:
            MODELS_DIR.mkdir(parents=True, exist_ok=True)
            STATE_FILE.write_text(
                json.dumps({"selected_model": self.selected_model}, indent=2),
                encoding="utf-8",
            )
        except Exception:
            pass

    def scan_local_onnx(self) -> list[dict[str, object]]:
        """Pindai file .onnx di model/piper (dan folder lokal lain di proyek)."""
        found: list[dict[str, object]] = []
        seen: set[str] = set()
        preset_filenames = {
            fname
            for meta in PRESET_CATALOG.values()
            for fname in meta["files"]
            if fname.endswith(".onnx")
        }

        search_roots = [MODELS_DIR, Path("models"), Path("model/piper"), Path(".")]
        for root in search_roots:
            if not root.exists():
                continue
            for p in root.rglob("*.onnx"):
                if ".venv" in p.parts:
                    continue
                name_low = p.name.lower()
                if any(skip in name_low for skip in ("silero", "kokoro", "whisper")):
                    continue
                if p.name in preset_filenames:
                    continue
                resolved = str(p.resolve())
                if resolved in seen:
                    continue
                seen.add(resolved)
                has_json = Path(str(p) + ".json").exists()
                lang = (
                    "ja"
                    if ("ja_jp" in name_low or "_jp" in name_low or "japanese" in name_low)
                    else ("id" if "id_id" in name_low else "id")
                )
                found.append({
                    "id": f"local::{p.as_posix()}",
                    "label": f"{p.as_posix()}" + ("" if has_json else " (kurang .onnx.json)"),
                    "path": p.as_posix(),
                    "lang": lang,
                    "ready": True,
                    "has_json": has_json,
                })
        return found

    def is_preset_ready(self, model_id: str) -> bool:
        if model_id.startswith("local::"):
            p = Path(model_id.split("::", 1)[1])
            return p.exists() and p.stat().st_size > 1024
        preset = PRESET_CATALOG.get(model_id)
        if not preset:
            return False
        return all(
            (MODELS_DIR / fname).exists() and (MODELS_DIR / fname).stat().st_size > 1024
            for fname in preset["files"]
        )

    def get_active_lang(self) -> str:
        if self.selected_model.startswith("local::"):
            low = self.selected_model.lower()
            if "ja_jp" in low or "_jp" in low or "japanese" in low:
                return "ja"
            return "id"
        preset = PRESET_CATALOG.get(self.selected_model)
        return preset["lang"] if preset else "ja"

    def get_status(self) -> dict[str, object]:
        # Taruh model lokal yang ditemukan di model/piper di urutan paling atas
        options: list[dict[str, object]] = []
        local_list = self.scan_local_onnx()
        options.extend(local_list)

        for pid, meta in PRESET_CATALOG.items():
            options.append({
                "id": pid,
                "label": meta["label"],
                "lang": meta["lang"],
                "ready": self.is_preset_ready(pid),
            })

        missing_json = False
        if self.selected_model.startswith("local::"):
            p = Path(self.selected_model.split("::", 1)[1])
            missing_json = p.exists() and not Path(str(p) + ".json").exists()

        return {
            "selected_model": self.selected_model,
            "ready": self.is_preset_ready(self.selected_model),
            "missing_json": missing_json,
            "lang": self.get_active_lang(),
            "models_dir": MODELS_DIR.as_posix(),
            "options": options,
        }

    def select_model(self, model_id: str) -> dict[str, object]:
        self.selected_model = str(model_id).strip() or "kokoro-jp-alpha"
        self._save_state()
        return self.get_status()

    @staticmethod
    def _ensure_pip_package(import_name: str, pip_spec: str) -> None:
        try:
            __import__(import_name)
        except ImportError:
            logger.info(f"Menginstal dependensi ringan {pip_spec}...")
            subprocess.check_call(
                [sys.executable, "-m", "pip", "install", "-q", pip_spec],
                stdout=subprocess.DEVNULL,
            )

    def download_preset(self, model_id: Optional[str] = None) -> dict[str, object]:
        target_id = model_id or self.selected_model
        preset = PRESET_CATALOG.get(target_id)
        if not preset:
            return {"ok": False, "message": "Pilih preset unduhan terlebih dahulu.", "status": self.get_status()}

        try:
            if preset["engine"] == "kokoro":
                self._ensure_pip_package("kokoro_onnx", "kokoro-onnx")
            else:
                self._ensure_pip_package("piper", "piper-tts")

            MODELS_DIR.mkdir(parents=True, exist_ok=True)
            for fname, url in preset["files"].items():
                dest = MODELS_DIR / fname
                if dest.exists() and dest.stat().st_size > 1024:
                    continue
                tmp = dest.with_suffix(dest.suffix + ".part")
                logger.info(f"Mengunduh {fname} ke {MODELS_DIR}...")
                req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
                with urllib.request.urlopen(req, timeout=120) as r_in, open(tmp, 'wb') as f_out:
                    while True:
                        chunk = r_in.read(65536)
                        if not chunk:
                            break
                        f_out.write(chunk)
                tmp.replace(dest)

            self.selected_model = target_id
            self._save_state()
            return {
                "ok": True,
                "message": f"Tersimpan di {MODELS_DIR.as_posix()} ({preset['lang'].upper()}).",
                "status": self.get_status(),
            }
        except Exception as exc:  # noqa: BLE001
            logger.warning(f"Gagal mengunduh model ONNX: {exc}")
            return {
                "ok": False,
                "message": f"Gagal unduh: {str(exc)[:100]}",
                "status": self.get_status(),
            }

    def synthesize_wav(self, jp_text: str, id_text: str = "", speed: float = 1.0) -> Optional[bytes]:
        """Hasilkan bytes WAV menggunakan model ONNX aktif di model/piper."""
        if not self.is_preset_ready(self.selected_model):
            return None

        lang = self.get_active_lang()
        text = (jp_text if lang == "ja" else (id_text or jp_text)).strip()
        if not text:
            return None

        try:
            if self.selected_model.startswith("kokoro-"):
                from kokoro_onnx import Kokoro
                import soundfile as sf

                if self._kokoro is None:
                    onnx_p = str(MODELS_DIR / "kokoro-v1.0.int8.onnx")
                    voices_p = str(MODELS_DIR / "voices-v1.0.bin")
                    self._kokoro = Kokoro(onnx_p, voices_p)

                preset = PRESET_CATALOG[self.selected_model]
                try:
                    samples, sr = self._kokoro.create(
                        text,
                        voice=preset["voice"],
                        speed=float(speed or 1.0),
                        lang="ja",
                    )
                except Exception:
                    phonemes = _jp_to_kokoro_phonemes(text)
                    samples, sr = self._kokoro.create(
                        phonemes,
                        voice=preset["voice"],
                        speed=float(speed or 1.0),
                        is_phonemes=True,
                    )
                buf = io.BytesIO()
                sf.write(buf, samples, sr, format="WAV")
                return buf.getvalue()

            self._ensure_pip_package("piper", "piper-tts")
            from piper.voice import PiperVoice

            if self.selected_model.startswith("local::"):
                onnx_path = Path(self.selected_model.split("::", 1)[1])
            else:
                preset = PRESET_CATALOG[self.selected_model]
                onnx_path = MODELS_DIR / preset["voice"]

            if self._piper_voice is None or self._piper_loaded_path != str(onnx_path):
                self._piper_voice = PiperVoice.load(str(onnx_path))
                self._piper_loaded_path = str(onnx_path)

            buf = io.BytesIO()
            with wave.open(buf, "wb") as wav_f:
                self._piper_voice.synthesize(text, wav_f, length_scale=1.0 / max(0.5, float(speed or 1.0)))
            return buf.getvalue()
        except Exception as exc:  # noqa: BLE001
            logger.warning(f"Piper/ONNX TTS gagal sintesis: {exc}")
            return None


_ONNX_TTS_MANAGER: Optional[LocalOnnxTTSManager] = None


def get_onnx_tts_manager() -> LocalOnnxTTSManager:
    global _ONNX_TTS_MANAGER
    if _ONNX_TTS_MANAGER is None:
        _ONNX_TTS_MANAGER = LocalOnnxTTSManager()
    return _ONNX_TTS_MANAGER
