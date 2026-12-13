# File: setup_jian_web.py
import json
import shutil
from pathlib import Path
from PIL import Image

Image.MAX_IMAGE_PIXELS = None

src_dir = Path("resources/avatar/model")
dst_dir = Path("resources/web/models/Jane-Doe")
dst_tex = dst_dir / "textures"
dst_tex.mkdir(parents=True, exist_ok=True)

# 1. Salin file utama dengan nama ASCII agar server HTTP pywebview tidak 404
shutil.copy2(src_dir / "简.moc3", dst_dir / "jian.moc3")
if (src_dir / "简.physics3.json").exists():
    shutil.copy2(src_dir / "简.physics3.json", dst_dir / "jian.physics3.json")
if (src_dir / "Scene1.motion3.json").exists():
    shutil.copy2(src_dir / "Scene1.motion3.json", dst_dir / "Scene1.motion3.json")

# 2. Kompres tekstur 8192px -> 4096px ke folder ASCII textures/
tex_list = []
for png in sorted((src_dir / "简.8192").glob("*.png")):
    out_png = dst_tex / png.name
    with Image.open(png) as img:
        if img.width > 4096 or img.height > 4096:
            img = img.resize((4096, 4096), Image.Resampling.LANCZOS)
        img.save(out_png, optimize=True)
    tex_list.append(f"textures/{png.name}")
    print(f"[OK] Tekstur siap: {out_png} ({out_png.stat().st_size:,} bytes)")

# 3. Salin 10 file .exp3.json ke nama ASCII yang cocok dengan avatar.js
exp_map = {
    "脸黑": "suram",
    "脸红": "malu",
    "血": "mimisan",
    "生气": "marah",
    "星星眼": "senang",
    "白眼": "kesal",
    "泪": "nangis",
    "爱心眼": "cinta",
    "右手": "sapa",
    "左手": "pikir",
}
exp_entries = []
for cn_name, id_name in exp_map.items():
    src_exp = src_dir / f"{cn_name}.exp3.json"
    if src_exp.exists():
        shutil.copy2(src_exp, dst_dir / f"{id_name}.exp3.json")
        exp_entries.append({"Name": id_name, "File": f"{id_name}.exp3.json"})

# 4. Tulis manifest jian.model3.json
model_data = json.loads((src_dir / "简.model3.json").read_text(encoding="utf-8"))
refs = model_data.setdefault("FileReferences", {})
refs["Moc"] = "jian.moc3"
refs["Textures"] = tex_list
if (dst_dir / "jian.physics3.json").exists():
    refs["Physics"] = "jian.physics3.json"
refs["Expressions"] = exp_entries
refs["Motions"] = {"Idle": [{"File": "Scene1.motion3.json"}]}

out_manifest = dst_dir / "jian.model3.json"
out_manifest.write_text(json.dumps(model_data, ensure_ascii=False, indent=2), encoding="utf-8")
print(f"[OK] Manifest selesai: {out_manifest} ({len(exp_entries)} ekspresi)")