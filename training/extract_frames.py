"""
從影片每隔幾秒抽一張圖，當作標註用的訓練資料。

用法：
    python extract_frames.py <影片或資料夾> <輸出資料夾> [--every 秒數]

例如（在 Seat_Detection 資料夾執行）：
    python training/extract_frames.py videos/lunch_1210.mp4 datasets/frames
    python training/extract_frames.py videos datasets/frames --every 5

- 給資料夾的話，會處理裡面所有影片
- 檔名格式為 <影片名>_<影格編號>.jpg，看檔名就知道是哪段影片、哪個時間點，
  之後切 train / val 時可以依影片分開
"""
import argparse
import os

import cv2

VIDEO_EXTS = (".mp4", ".avi", ".mov", ".mkv", ".wmv")


def extract(video_path, out_dir, every_sec):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"  [錯誤] 打不開 {video_path}")
        return 0
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    step = max(1, round(fps * every_sec))
    name = os.path.splitext(os.path.basename(video_path))[0]

    index = saved = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if index % step == 0:
            cv2.imwrite(os.path.join(out_dir, f"{name}_{index:06d}.jpg"), frame)
            saved += 1
        index += 1
    cap.release()
    print(f"  {os.path.basename(video_path)}：{index} 個影格，存下 {saved} 張")
    return saved


def main():
    parser = argparse.ArgumentParser(description="從影片抽圖")
    parser.add_argument("source", help="影片檔，或放影片的資料夾")
    parser.add_argument("out_dir", help="輸出資料夾")
    parser.add_argument("--every", type=float, default=3, help="每隔幾秒抽一張（預設 3）")
    args = parser.parse_args()

    if os.path.isdir(args.source):
        videos = sorted(
            os.path.join(args.source, f)
            for f in os.listdir(args.source)
            if f.lower().endswith(VIDEO_EXTS)
        )
    else:
        videos = [args.source]
    if not videos:
        print("找不到影片")
        return

    os.makedirs(args.out_dir, exist_ok=True)
    total = sum(extract(v, args.out_dir, args.every) for v in videos)
    print(f"完成，共 {total} 張，存在 {args.out_dir}")


if __name__ == "__main__":
    main()
