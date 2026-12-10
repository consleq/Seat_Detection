"""
把 Roboflow 匯出的 YOLOv8 資料集重新對應類別：
    seated   -> sitting (0)
    sleeping -> sitting (0)
    standing -> standing (1)

- 類別 id 一律從來源的 data.yaml 讀取，不用猜 Roboflow 的排序
- 如果標註是 segmentation 的多邊形（一行超過 5 個數字），會自動轉成 bounding box
- 原始資料不會被修改，結果輸出到新資料夾

用法：
    python remap_classes.py <來源資料夾> <輸出資料夾>
例如：
    python remap_classes.py sitting-standing-sleeping-1 sss_remapped
"""
import os
import shutil
import sys

import yaml

# 來源類別名稱 -> 目標類別名稱；沒列在這裡的類別會被刪掉
CLASS_MAP = {
    "seated": "sitting",
    "sitting": "sitting",
    "sleeping": "sitting",
    "standing": "standing",
}
TARGET_NAMES = ["sitting", "standing"]  # 目標類別 id 順序：0=sitting, 1=standing

SPLITS = ["train", "valid", "test"]
IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def line_to_box(parts):
    """把一行標註（bbox 或多邊形）轉成 (xc, yc, w, h)，都是 0~1 的正規化座標。"""
    nums = [float(v) for v in parts]
    if len(nums) == 4:  # 本來就是 bbox
        return nums
    xs, ys = nums[0::2], nums[1::2]  # 多邊形：x1 y1 x2 y2 ...
    x1, x2 = max(min(xs), 0.0), min(max(xs), 1.0)
    y1, y2 = max(min(ys), 0.0), min(max(ys), 1.0)
    return [(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1]


def main(src, dst):
    with open(os.path.join(src, "data.yaml"), encoding="utf-8") as f:
        names = yaml.safe_load(f)["names"]
    if isinstance(names, dict):  # 有些版本的 names 是 {0: 'a', 1: 'b'}
        names = [names[k] for k in sorted(names)]
    print("來源類別：", dict(enumerate(names)))

    id_map = {}
    for i, n in enumerate(names):
        target = CLASS_MAP.get(n.strip().lower())
        if target is None:
            print(f"  [略過] 類別 '{n}' 不在 CLASS_MAP 裡，它的標註會被刪掉")
        else:
            id_map[i] = TARGET_NAMES.index(target)
    print("id 對應：", id_map)

    counts = {n: 0 for n in TARGET_NAMES}
    for split in SPLITS:
        img_dir = os.path.join(src, split, "images")
        lbl_dir = os.path.join(src, split, "labels")
        if not os.path.isdir(img_dir):
            continue
        out_img = os.path.join(dst, split, "images")
        out_lbl = os.path.join(dst, split, "labels")
        os.makedirs(out_img, exist_ok=True)
        os.makedirs(out_lbl, exist_ok=True)

        for fname in os.listdir(img_dir):
            if not fname.lower().endswith(IMG_EXTS):
                continue
            stem = os.path.splitext(fname)[0]
            shutil.copy2(os.path.join(img_dir, fname), os.path.join(out_img, fname))

            new_lines = []
            lbl_path = os.path.join(lbl_dir, stem + ".txt")
            if os.path.exists(lbl_path):
                with open(lbl_path, encoding="utf-8") as f:
                    for line in f:
                        parts = line.split()
                        if len(parts) < 5:
                            continue
                        old_id = int(parts[0])
                        if old_id not in id_map:
                            continue
                        box = line_to_box(parts[1:])
                        if box[2] <= 0 or box[3] <= 0:
                            continue
                        new_id = id_map[old_id]
                        counts[TARGET_NAMES[new_id]] += 1
                        new_lines.append(f"{new_id} " + " ".join(f"{v:.6f}" for v in box))
            with open(os.path.join(out_lbl, stem + ".txt"), "w", encoding="utf-8") as f:
                f.write("\n".join(new_lines))

    data = {"path": os.path.abspath(dst), "names": dict(enumerate(TARGET_NAMES))}
    for split in SPLITS:
        if os.path.isdir(os.path.join(dst, split, "images")):
            data["val" if split == "valid" else split] = f"{split}/images"
    with open(os.path.join(dst, "data.yaml"), "w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, allow_unicode=True, sort_keys=False)

    print("完成！各類別標註數量：", counts)
    print("新的 data.yaml：", os.path.join(dst, "data.yaml"))


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print(__doc__)
        sys.exit(1)
    main(sys.argv[1], sys.argv[2])
