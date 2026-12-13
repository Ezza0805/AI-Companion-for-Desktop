"""
tests/test_stage1_l2d_assets.py — Pre-flight Check Aset Live2D (Jane Doe)
=========================================================================
Memverifikasi keberadaan dan kelengkapan aset model Live2D Jane Doe
(`resources/web/models/Jane-Doe`) serta file pendukung renderer sebelum
integrasi UI dijalankan.

Jalankan:
    python tests/test_stage1_l2d_assets.py

Exit code:
    0 -> Seluruh aset & referensi valid
    1 -> Terdapat direktori/file yang hilang atau JSON tidak valid
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

# Pastikan stdout mendukung karakter UTF-8 di Windows.
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

PROJECT_ROOT = Path(__file__).resolve().parent.parent
AVATAR_DIR = PROJECT_ROOT / "resources" / "avatar"
MODEL_DIR = PROJECT_ROOT / "resources" / "web" / "models" / "Jane-Doe"
MODEL_JSON_PATH = MODEL_DIR / "jian.model3.json"

EXPECTED_EXPRESSIONS: list[str] = [
    "cinta.exp3.json",
    "kesal.exp3.json",
    "malu.exp3.json",
    "marah.exp3.json",
    "mimisan.exp3.json",
    "nangis.exp3.json",
    "pikir.exp3.json",
    "sapa.exp3.json",
    "senang.exp3.json",
    "suram.exp3.json",
]

EXPECTED_RENDERER_FILES: list[Path] = [
    PROJECT_ROOT / "resources" / "web" / "index.html",
    PROJECT_ROOT / "resources" / "web" / "avatar.js",
    AVATAR_DIR / "index.html",
    AVATAR_DIR / "avatar_bridge.js",
]

SEP = "─" * 68
SEP2 = "═" * 68


class AssetCheckReport:
    """Pencatat hasil verifikasi aset [OK] vs [MISSING]."""

    def __init__(self) -> None:
        self.ok_count: int = 0
        self.missing_count: int = 0

    @staticmethod
    def rel(path: Path) -> str:
        try:
            return path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
        except ValueError:
            return path.as_posix()

    def record_ok(self, label: str, path: Path, extra: str = "") -> None:
        self.ok_count += 1
        suffix = f" ({extra})" if extra else ""
        print(f"  [OK]      {label:<22} -> {self.rel(path)}{suffix}")

    def record_missing(self, label: str, path: Path, reason: str = "") -> None:
        self.missing_count += 1
        suffix = f" ({reason})" if reason else ""
        print(f"  [MISSING] {label:<22} -> {self.rel(path)}{suffix}")

    def check_file(self, label: str, path: Path, min_bytes: int = 0) -> bool:
        path_str = str(path)
        if not os.path.isfile(path_str):
            self.record_missing(label, path)
            return False

        size = os.path.getsize(path_str)
        if size <= min_bytes and min_bytes >= 0 and label == "Moc Mesh":
            self.record_missing(label, path, f"ukuran {size} byte <= 0 byte")
            return False

        self.record_ok(label, path, f"{size:,} bytes")
        return True


def verify_live2d_assets() -> int:
    report = AssetCheckReport()

    print()
    print(SEP2)
    print("  Pre-Flight Check Aset Model Live2D: Jane Doe")
    print(f"  Project root: {PROJECT_ROOT}")
    print(SEP2)

    # ── 1. Direktori model & file utama jian.model3.json ──────────────────
    print(f"\n{SEP}")
    print("  1. Direktori & File Utama Model")
    print(SEP)

    if os.path.isdir(str(MODEL_DIR)):
        report.record_ok("Model Directory", MODEL_DIR)
    else:
        report.record_missing("Model Directory", MODEL_DIR)

    model_data: dict | None = None
    if os.path.isfile(str(MODEL_JSON_PATH)):
        try:
            with open(MODEL_JSON_PATH, "r", encoding="utf-8") as f:
                model_data = json.load(f)
            report.record_ok("Model Manifest", MODEL_JSON_PATH)
        except json.JSONDecodeError as e:
            report.record_missing("Model Manifest", MODEL_JSON_PATH, f"JSON tidak valid: {e}")
        except Exception as e:
            report.record_missing("Model Manifest", MODEL_JSON_PATH, f"Gagal baca UTF-8: {e}")
    else:
        report.record_missing("Model Manifest", MODEL_JSON_PATH)

    # ── 2. Verifikasi seluruh FileReferences di dalam jian.model3.json ────
    print(f"\n{SEP}")
    print("  2. Referensi Aset (FileReferences)")
    print(SEP)

    if model_data is not None:
        file_refs = model_data.get("FileReferences", {})
        if not isinstance(file_refs, dict):
            file_refs = {}

        # 2a. Moc (.moc3) — wajib ada & ukuran > 0 byte
        moc_rel = file_refs.get("Moc")
        if isinstance(moc_rel, str) and moc_rel.strip():
            moc_path = MODEL_DIR / moc_rel
            report.check_file("Moc Mesh", moc_path, min_bytes=0)
        else:
            report.record_missing("Moc Mesh", MODEL_DIR / "jian.moc3", "key 'Moc' tidak ditemukan di JSON")

        # 2b. Textures (list PNG)
        textures = file_refs.get("Textures", [])
        if isinstance(textures, list) and textures:
            for idx, tex_rel in enumerate(textures, start=1):
                tex_path = MODEL_DIR / str(tex_rel)
                report.check_file(f"Texture #{idx}", tex_path)
        else:
            report.record_missing("Textures", MODEL_DIR / "textures", "list 'Textures' kosong di JSON")

        # 2c. Expressions (list 10 ekspresi)
        expressions = file_refs.get("Expressions", [])
        seen_expr_files: set[str] = set()
        if isinstance(expressions, list) and expressions:
            for item in expressions:
                if isinstance(item, dict):
                    exp_name = str(item.get("Name", "")).strip() or "Expression"
                    exp_rel = str(item.get("File", "")).strip()
                else:
                    exp_name = "Expression"
                    exp_rel = str(item).strip()

                if not exp_rel:
                    continue
                seen_expr_files.add(Path(exp_rel).name)
                report.check_file(f"Expr [{exp_name}]", MODEL_DIR / exp_rel)
        else:
            report.record_missing("Expressions", MODEL_DIR, "list 'Expressions' kosong di JSON")

        # Pastikan 10 file ekspresi wajib tercakup
        for expected_exp in EXPECTED_EXPRESSIONS:
            if expected_exp not in seen_expr_files:
                report.check_file("Expr (Expected)", MODEL_DIR / expected_exp)

        # 2d. Motions (object grup animasi -> list motion3.json)
        motions = file_refs.get("Motions", {})
        seen_motion_files: set[str] = set()
        if isinstance(motions, dict) and motions:
            for group_name, entries in motions.items():
                if not isinstance(entries, list):
                    continue
                group_label = group_name if group_name else "Default"
                for idx, entry in enumerate(entries, start=1):
                    motion_rel = (
                        str(entry.get("File", "")).strip()
                        if isinstance(entry, dict)
                        else str(entry).strip()
                    )
                    if not motion_rel:
                        continue
                    seen_motion_files.add(Path(motion_rel).name)
                    report.check_file(f"Motion [{group_label}#{idx}]", MODEL_DIR / motion_rel)
        else:
            report.record_missing("Motions", MODEL_DIR / "Scene1.motion3.json", "object 'Motions' kosong di JSON")

        if "Scene1.motion3.json" not in seen_motion_files:
            report.check_file("Motion (Expected)", MODEL_DIR / "Scene1.motion3.json")
    else:
        # Fallback pengecekan file wajib jika jian.model3.json belum ada / gagal parse
        report.check_file("Moc Mesh", MODEL_DIR / "jian.moc3", min_bytes=0)
        for expected_exp in EXPECTED_EXPRESSIONS:
            report.check_file("Expr (Expected)", MODEL_DIR / expected_exp)
        report.check_file("Motion (Expected)", MODEL_DIR / "Scene1.motion3.json")

    # ── 3. File Pendukung Renderer ─────────────────────────────────────────
    print(f"\n{SEP}")
    print("  3. File Pendukung Renderer")
    print(SEP)

    for renderer_file in EXPECTED_RENDERER_FILES:
        report.check_file("Renderer Asset", renderer_file)

    # ── 4. Ringkasan ───────────────────────────────────────────────────────
    total = report.ok_count + report.missing_count
    print(f"\n{SEP2}")
    print("  RINGKASAN VERIFIKASI ASET LIVE2D")
    print(SEP2)
    print(f"  Total diperiksa : {total}")
    print(f"  Valid  [OK]     : {report.ok_count}")
    print(f"  Hilang [MISSING]: {report.missing_count}")

    if report.missing_count > 0:
        print("\n  [FAIL] Masih ada aset yang hilang. Lengkapi sebelum integrasi UI.")
        print(SEP2)
        print()
        return 1

    print("\n  [PASS] Seluruh aset model Live2D Jane Doe dan renderer siap digunakan!")
    print(SEP2)
    print()
    return 0


if __name__ == "__main__":
    sys.exit(verify_live2d_assets())
