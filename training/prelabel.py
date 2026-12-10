"""
用 yolov8n-pose 加上系統現有的坐姿判斷（pose_seat_detection.is_seated），
自動幫抽出來的圖產生 sitting / standing 標註，之後只要人工修正就好。

用法（在 Seat_Detection 資料夾執行）：
    python training/prelabel.py <圖片資料夾> <輸出資料夾> [--model yolov8n-pose.pt] [--conf 0.4]

例如：
    python training/prelabel.py datasets/frames datasets/prelabeled

輸出（YOLO 格式，可直接上傳到 Roboflow，或匯入 CVAT / Label Studio）：
    datasets/prelabeled/
      images/      複製過來的圖片
      labels/      每張圖一個 .txt，每行：類別 x中心 y中心 寬 高（0~1）
      classes.txt  類別名稱
      data.yaml

類別：0=sitting、1=standing（跟 remap_classes.py 一致）
這只是「草稿」，一定要人工檢查，特別是被桌子擋住、趴桌、站在桌邊的人。
"""
import argparse
import os
import shutil
import sys

import yaml
from ultralytics import YOLO

# 讓這支程式可以 import 上一層 Seat_Detection 裡的 pose_seat_detection.py
SEAT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, SEAT_DIR)
from pose_seat_detection import is_seated  # noqa: E402

CLASS_NAMES = ["sitting", "standing"]
IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def main():
    parser = argparse.ArgumentParser(description="自動產生 sitting / standing 標註草稿")
    parser.add_argument("img_dir", help="圖片資料夾（例如 extract_frames.py 的輸出）")
    parser.add_argument("out_dir", help="輸出資料夾")
    parser.add_argument(
        "--model",
        default=os.path.join(SEAT_DIR, "yolov8n-pose.pt"),
        help="pose 模型（預設用 Seat_Detection 裡的 yolov8n-pose.pt）",
    )
    parser.add_argument("--conf", type=float, default=0.4, help="人體偵測信心門檻（預設 0.4，跟 main.py 一樣）")
    args = parser.parse_args()

    model_path = args.model if os.path.exists(args.model) else "yolov8n-pose.pt"  # 找不到就讓 ultralytics 自動下載
    model = YOLO(model_path)

    out_img = os.path.join(args.out_dir, "images")
    out_lbl = os.path.join(args.out_dir, "labels")
    os.makedirs(out_img, exist_ok=True)
    os.makedirs(out_lbl, exist_ok=True)

    files = sorted(f for f in os.listdir(args.img_dir) if f.lower().endswith(IMG_EXTS))
    if not files:
        print("找不到圖片")
        return

    counts = {name: 0 for name in CLASS_NAMES}
    for i, fname in enumerate(files, 1):
        src = os.path.join(args.img_dir, fname)
        result = model(src, classes=[0], conf=args.conf, verbose=False)[0]

        lines = []
        if result.boxes is not None and len(result.boxes):
            boxes = result.boxes.xywhn.cpu().tolist()
            kpts_all = (
                result.keypoints.xy.cpu().tolist()
                if result.keypoints is not None and result.keypoints.xy is not None
                else [[] for _ in boxes]
            )
            conf_all = (
                result.keypoints.conf.cpu().tolist()
                if result.keypoints is not None and result.keypoints.conf is not None
                else [None for _ in boxes]
            )
            for box, kpts, conf in zip(boxes, kpts_all, conf_all):
                cls = 0 if is_seated(kpts, conf) else 1
                counts[CLASS_NAMES[cls]] += 1
                lines.append(f"{cls} " + " ".join(f"{v:.6f}" for v in box))

        shutil.copy2(src, os.path.join(out_img, fname))
        with open(os.path.join(out_lbl, os.path.splitext(fname)[0] + ".txt"), "w", encoding="utf-8") as f:
            f.write("\n".join(lines))
        if i % 50 == 0 or i == len(files):
            print(f"  {i}/{len(files)}")

    with open(os.path.join(args.out_dir, "classes.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(CLASS_NAMES))
    with open(os.path.join(args.out_dir, "data.yaml"), "w", encoding="utf-8") as f:
        yaml.safe_dump(
            {"path": os.path.abspath(args.out_dir), "train": "images", "val": "images",
             "names": dict(enumerate(CLASS_NAMES))},
            f, allow_unicode=True, sort_keys=False,
        )

    print("完成！草稿標註數量：", counts)
    print("下一步：上傳到 Roboflow（或用 CVAT / Label Studio 開啟）逐張修正")


if __name__ == "__main__":
    main()
