import json
import shutil
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
SRC_DIR = ROOT_DIR / "dataset" / "raw" / "Mastitis" / "train"
OUT_DIR = ROOT_DIR / "dataset" / "raw" / "mastitis_clean"
COCO_FILE = SRC_DIR / "_annotations.coco.json"

OUT_DIR.mkdir(parents=True, exist_ok=True)

with open(COCO_FILE, "r", encoding="utf-8") as f:
    data = json.load(f)

# 'mastitis' naav aslelya categories shodhu
mastitis_cat_ids = {
    c["id"] for c in data["categories"]
    if "mastitis" in c["name"].lower()
}

print("Found categories:", data["categories"])
print("Mastitis category IDs:", mastitis_cat_ids)

# Jya images madhe mastitis che label aahe tya images che IDs gheu
mastitis_img_ids = {
    ann["image_id"] for ann in data["annotations"]
    if ann["category_id"] in mastitis_cat_ids
}

copied = 0
for img in data["images"]:
    if img["id"] in mastitis_img_ids:
        src_path = SRC_DIR / img["file_name"]
        if src_path.exists():
            shutil.copy2(src_path, OUT_DIR / img["file_name"])
            copied += 1

print(f"Done! {copied} mastitis photos copied to: {OUT_DIR}")