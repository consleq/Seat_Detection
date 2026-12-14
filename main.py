"""以 YOLO 即時偵測椅子及人體，判斷座位占用。"""

# argparse 讀取命令列參數
import argparse
import json
import math
from pathlib import Path
# monotonic 計時不受使用者調整系統時間影響
import time
from uuid import uuid4

import cv2

from live_tracking import LiveSeats, PersonMotion
from stable_seats import StableSeats
from seat_selector import CAMERA_ID, load_seats
from pose_seat_detection import KPT_CONF_TH, SeatState, evaluate_seat_occupancy
from model_seat_detection import (
    PostureSmoother, assign_postures, dedupe_boxes, drop_small_boxes,
    evaluate_seat_occupancy_by_class, model_imgsz, posture_classes,
)


WINDOW = "Restaurant Seat Detection"
DEFAULT_MODEL = "models/seat.pt"
TEMP_SEATS_PATH = Path(__file__).resolve().with_name("temp_seats.json")
SNAPSHOT_INTERVAL = 0.5
FIREBASE_INTERVAL = 1.0
HEARTBEAT_INTERVAL = 15.0
JOINT_MARKERS = (
    (11, "L Hip", (0, 255, 255)),
    (12, "R Hip", (0, 255, 255)),
    (13, "L Knee", (0, 165, 255)),
    (14, "R Knee", (0, 165, 255)),
    (15, "L Ankle", (0, 0, 255)),
    (16, "R Ankle", (0, 0, 255)),
)


def parse_args():
    # 直接執行時採用 default, 也能以命令列暫時覆寫辨識參數
    # 例如: python main.py --no-firebase
    parser = argparse.ArgumentParser(description="即時偵測椅子並判斷占用狀態。")
    parser.add_argument("--seats", type=Path, help="使用固定座位設定檔並關閉即時椅子偵測")
    parser.add_argument("--model", default=DEFAULT_MODEL,
                        help="坐姿/站姿偵測模型（預設 models/seat.pt）；"
                             "給 yolov8n-pose.pt 則改用舊的關節點判斷")
    parser.add_argument("--imgsz", type=int,
                        help="推論輸入尺寸，預設沿用模型訓練時的 imgsz；CPU 太慢可改小，例如 640")
    parser.add_argument("--conf", type=float, default=0.4, help="人體偵測信心門檻")
    parser.add_argument("--posture-conf", type=float, default=0.15,
                        help="坐姿模型判斷坐 / 站的信心門檻（預設 0.15）")
    parser.add_argument("--chair-model", default="yolov8n.pt",
                        help="COCO 物件偵測模型，負責找人與椅子")
    parser.add_argument("--chair-conf", type=float, default=0.35, help="椅子偵測信心門檻")
    parser.add_argument("--occupy-seconds", type=float, default=5.0,
                        help="確認坐姿占用所需秒數")
    parser.add_argument("--empty-seconds", type=float, default=10.0,
                        help="確認空位所需的連續無人秒數（預設 10）")
    parser.add_argument("--movement-threshold", type=float, default=0.12,
                        help="顯示 Moving 所需的中心位移與人體框高度比（預設 0.12）")
    parser.add_argument("--no-firebase", action="store_true", help="只執行本機辨識")
    parser.add_argument("--restaurant-id", default="test",
                        help="Firestore 餐廳文件 ID（預設 test，UI 隔離開發可用 ui_dev）")
    parser.add_argument("--video", type=Path, default=None,
                        help="改用影片檔案（.mp4 等）取代實體鏡頭進行網頁模擬測試")
    parser.add_argument("--loop", action="store_true", help="搭配 --video 循環播放")
    parser.add_argument("--headless", action="store_true", help="不開啟 OpenCV 視窗")
    parser.add_argument("--stop-file", type=Path, default=None, help="偵測到此檔案時優雅停止")
    parser.add_argument("--preview-file", type=Path, default=None, help="定期輸出 JPEG 預覽幀供網頁顯示")
    args = parser.parse_args()
    # conf 是模型對人體偵測的信心
    # 拒絕超出範圍的數值, 以及 NaN 或無限大
    if not math.isfinite(args.conf) or not 0 < args.conf <= 1:
        parser.error("--conf 必須大於 0 且不超過 1。")
    if not math.isfinite(args.posture_conf) or not 0 < args.posture_conf <= 1:
        parser.error("--posture-conf 必須大於 0 且不超過 1。")
    if not math.isfinite(args.chair_conf) or not 0 < args.chair_conf <= 1:
        parser.error("--chair-conf 必須大於 0 且不超過 1。")
    if args.imgsz is not None and (args.imgsz < 32 or args.imgsz % 32):
        parser.error("--imgsz 必須是 32 的倍數，例如 640、960、1280。")
    if not math.isfinite(args.movement_threshold) or args.movement_threshold <= 0:
        parser.error("--movement-threshold 必須是正數。")
    for name in ("occupy_seconds", "empty_seconds"):
        value = getattr(args, name)
        if not math.isfinite(value) or value < 0:
            parser.error(f"--{name.replace('_', '-')} 必須是非負秒數。")
    return args


def load_fixed_config(path):
    config = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict) or config.get("version") != 1:
        raise ValueError("不支援的座位設定格式，請用 seat_selector.py 重新設定。")
    # 沿用框選時記錄的解析度, 讓像素座標能對上實際影像
    size = config["image_size"]
    width, height = size["width"], size["height"]
    if type(width) is not int or type(height) is not int or min(width, height) <= 0:
        raise ValueError("座位設定中的解析度必須是正整數。")
    return config, load_seats(path, width, height), width, height


def connect_firebase(restaurant_id="test"):
    try:
        import firebase_sync
    except ModuleNotFoundError as exc:
        if exc.name != "firebase_admin":
            raise
        print("未安裝 firebase-admin，使用本機辨識。")
        return None, None
    try:
        rest = firebase_sync.init_firebase(restaurant_id=restaurant_id)
        print(f"已連線 Firestore：restaurants/{restaurant_id}/seats")
        return firebase_sync, rest
    except FileNotFoundError:
        print("找不到 Firebase 憑證，使用本機辨識。")
        return None, None


def write_temp_seats(snapshot):
    pending = TEMP_SEATS_PATH.with_suffix(".json.tmp")
    pending.write_text(json.dumps(snapshot, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    pending.replace(TEMP_SEATS_PATH)


def main():
    args = parse_args()
    live = args.seats is None
    if live:
        live_seats = LiveSeats()
    else:
        config, fixed_seats, width, height = load_fixed_config(args.seats)
        fixed_states = [SeatState() for _ in fixed_seats]
    motion = PersonMotion(args.movement_threshold)

    from ultralytics import YOLO

    model_path = Path(args.model)
    if model_path.parent != Path(".") and not model_path.exists():
        raise FileNotFoundError(
            f"找不到模型 {model_path}。請把訓練好的 best.pt 放到 models/ 並改名為 seat.pt，"
            "或用 --model 指定路徑。"
        )
    print(f"載入模型 {args.model}。")
    model = YOLO(args.model)
    # 坐姿模型（detect）直接分出 seated / standing；姿勢模型（pose）沿用關節點規則。
    use_pose = model.task == "pose"
    if use_pose:
        if model.names.get(0) != "person":
            raise ValueError("請使用 class 0 為 person 的 YOLO 姿勢模型，例如 yolov8n-pose.pt。")
        person_classes, seated_classes = [0], set()
        imgsz = args.imgsz or 640
    elif model.task == "detect":
        seated_list, standing_list = posture_classes(model.names)
        person_classes, seated_classes = seated_list + standing_list, set(seated_list)
        imgsz = args.imgsz or model_imgsz(model)
    else:
        raise ValueError("不支援的模型類型，請使用坐姿/站姿偵測模型或 YOLO 姿勢模型。")
    print(f"判斷方式：{'關節點規則' if use_pose else '坐姿模型'}，類別 {dict(model.names)}，輸入尺寸 {imgsz}。")
    # 坐姿模型模式下，COCO 模型負責找人（即時模式也同時找椅子）。
    if live or not use_pose:
        print(f"載入 COCO 偵測模型 {args.chair_model}（首次使用且本機沒有檔案時，可能需要下載）。")
        chair_model = YOLO(args.chair_model)
        if chair_model.task != "detect":
            raise ValueError("請使用 COCO 物件偵測模型，例如 yolov8n.pt。")
        coco_ids = {name: class_id for class_id, name in chair_model.names.items()}
        chair_class = coco_ids.get("chair")
        coco_person = coco_ids.get("person")
        if live and chair_class is None:
            raise ValueError("COCO 偵測模型缺少 chair 類別。")
        if not use_pose and coco_person is None:
            raise ValueError("COCO 偵測模型缺少 person 類別。")
    smoother = PostureSmoother()
    firebase, rest = (None, None) if args.no_firebase else connect_firebase(args.restaurant_id)
    stable_seats = StableSeats() if live and firebase else None
    session_id = uuid4().hex
    published = {}
    fixed_published = False
    fixed_status_cache = {}
    latest_snapshot = saved_snapshot = None
    last_snapshot_at = last_sync_at = last_preview_at = last_heartbeat_at = -math.inf

    # 3. 開啟影片檔或透過 Windows DirectShow 開啟與框選工具相同編號的相機
    using_video = args.video is not None
    video_frame_interval = 0.0
    if using_video:
        if not args.video.is_file():
            raise ValueError(f"找不到影片檔案：{args.video}")
        cap = cv2.VideoCapture(str(args.video))
        src_fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
        video_frame_interval = 1.0 / src_fps if src_fps > 0 else (1.0 / 24.0)
    else:
        cap = cv2.VideoCapture(CAMERA_ID, cv2.CAP_DSHOW)
    try:
        if not cap.isOpened():
            if using_video:
                raise RuntimeError(f"無法開啟影片檔案：{args.video}")
            raise RuntimeError(f"無法開啟相機 {CAMERA_ID}，請修改 seat_selector.py 的 CAMERA_ID 後重試。")
        if not live:
            if not using_video:
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            if firebase:
                firebase.upload_seats(rest, config)
                fixed_published = True
        if not args.headless:
            cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
        if firebase and rest is not None:
            firebase.update_heartbeat(rest, "online")
            last_heartbeat_at = time.monotonic()
        print("即時椅子偵測" if live else f"已載入 {len(fixed_seats)} 個固定座位。")
        occupy_rule = f"坐姿持續 {args.occupy_seconds:g} 秒" if args.occupy_seconds else "偵測到坐姿立即"
        print(f"座位內{occupy_rule}判為占用，連續無人 {args.empty_seconds:g} 秒判為空位。")
        print("按 Q / Esc 或關閉視窗結束。")
        next_frame_at = time.monotonic()
        while True:
            if args.stop_file is not None and args.stop_file.exists():
                print("收到停止訊號，正在優雅結束。")
                break
            if using_video and video_frame_interval > 0:
                now_t = time.monotonic()
                if now_t < next_frame_at:
                    time.sleep(next_frame_at - now_t)
                next_frame_at = max(next_frame_at + video_frame_interval, time.monotonic())
            # 4. 逐張讀取影格, 讀取失敗就停止, 不把斷線當作空位
            ok, frame = cap.read()
            if not ok or frame is None:
                if using_video and args.loop:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    ok, frame = cap.read()
                if not ok or frame is None:
                    if using_video:
                        print("影片播放結束。")
                        break
                    raise RuntimeError("無法讀取相機影格，已停止辨識；請確認 Iriun 連線。")
            if live:
                height, width = frame.shape[:2]
            elif frame.shape[:2] != (height, width):
                raise ValueError("實際相機解析度與座位設定不符，請以相同解析度重新框選。")
            # 5. 偵測人體與椅子, 回傳結果是清單, 單張畫面取第 0 筆
            # xyxy 為 [左, 上, 右, 下], 轉到 CPU 後再轉成 Python 清單
            keypoints, confidences = [], None
            chair_boxes, chair_scores = [], []
            if use_pose:
                result = model(frame, classes=[0], conf=args.conf, verbose=False)[0]
                boxes = [] if result.boxes is None else result.boxes.xyxy.cpu().tolist()
                if result.keypoints is not None and result.keypoints.xy is not None:
                    keypoints = result.keypoints.xy.cpu().tolist()
                if result.keypoints is not None and result.keypoints.conf is not None:
                    confidences = result.keypoints.conf.cpu().tolist()
            if live or not use_pose:
                # COCO 模型一次找人與椅子, 各自套用自己的信心門檻
                wanted = ([chair_class] if live else []) + ([] if use_pose else [coco_person])
                det = chair_model(
                    frame, classes=wanted, conf=min(args.conf, args.chair_conf), verbose=False,
                )[0]
                boxes_all = [] if det.boxes is None else det.boxes.xyxy.cpu().tolist()
                cls_all = [] if det.boxes is None else det.boxes.cls.int().cpu().tolist()
                conf_all = [] if det.boxes is None else det.boxes.conf.cpu().tolist()
                if not use_pose:
                    boxes = [
                        b for b, c, s in zip(boxes_all, cls_all, conf_all)
                        if c == coco_person and s >= args.conf
                    ]
                for b, c, s in zip(boxes_all, cls_all, conf_all):
                    if live and c == chair_class and s >= args.chair_conf:
                        chair_boxes.append(b)
                        chair_scores.append(s)
            if not use_pose:
                # 坐姿模型只負責判斷每個人坐或站
                posture = model(
                    frame, classes=person_classes, conf=args.posture_conf,
                    imgsz=imgsz, verbose=False,
                )[0]
                p_boxes = [] if posture.boxes is None else posture.boxes.xyxy.cpu().tolist()
                p_cls = [] if posture.boxes is None else posture.boxes.cls.int().cpu().tolist()
                p_conf = [] if posture.boxes is None else posture.boxes.conf.cpu().tolist()
                labels = assign_postures(boxes, p_boxes, p_cls, p_conf, seated_classes)
            now = time.monotonic()
            if not use_pose:
                labels = smoother.update(boxes, labels, now)
            if live:
                # 同一張椅子被框兩次時只留一個, 避免重複座位
                chair_boxes, chair_scores = drop_small_boxes(chair_boxes, chair_scores, height)
                chair_boxes = dedupe_boxes(chair_boxes, chair_scores)
                live_seats.update_boxes(chair_boxes, now, width, height)
                seats = [seat.as_seat() for seat in live_seats.seats]
            else:
                seats = fixed_seats
            moving = motion.update(boxes, now)
            if use_pose:
                seat_observations, seated = evaluate_seat_occupancy(
                    seats, boxes, keypoints, confidences,
                )
            else:
                seat_observations, seated = evaluate_seat_occupancy_by_class(
                    seats, boxes, labels, height,
                )
            if live:
                active = live_seats.update_occupancy(
                    seat_observations, now, args.occupy_seconds, args.empty_seconds,
                )
                seat_rows = [(seat.as_seat(), seat.state, detected) for seat, detected in active]
                latest_snapshot = {
                    "version": 1,
                    "image_size": {"width": width, "height": height},
                    "seats": [
                        {**seat, "status": "checking" if state.occupied is None else state.occupied}
                        for seat, state, _ in seat_rows
                    ],
                }
                if latest_snapshot != saved_snapshot and now - last_snapshot_at >= SNAPSHOT_INTERVAL:
                    write_temp_seats(latest_snapshot)
                    saved_snapshot = latest_snapshot
                    last_snapshot_at = now
                if stable_seats is not None:
                    stable_seats.update(active, now)
                    if now - last_sync_at >= FIREBASE_INTERVAL:
                        published = firebase.sync_live_seats(
                            rest, session_id, stable_seats.snapshot(), published,
                        )
                        last_sync_at = now
            else:
                seat_rows = list(zip(seats, fixed_states, seat_observations))
                for seat, state, detected in seat_rows:
                    state.update(detected, now, args.occupy_seconds, args.empty_seconds)
                    if firebase:
                        status = "checking" if state.occupied is None else state.occupied
                        if fixed_status_cache.get(seat["id"]) != status:
                            firebase.update_status(seat["id"], status)
                            fixed_status_cache[seat["id"]] = status

            if firebase and rest is not None and now - last_heartbeat_at >= HEARTBEAT_INTERVAL:
                firebase.update_heartbeat(rest, "online")
                last_heartbeat_at = now

            # 藍框為偵測到坐姿的人，灰框為其餘人（Stand 站姿、? 坐姿模型沒判斷到）。
            for box, is_seated, is_moving in zip(boxes, seated, moving):
                x1, y1, x2, y2 = map(int, box)
                color = (255, 160, 0) if is_seated else (160, 160, 160)
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2 if is_seated else 1)
                if is_seated:
                    label = "Sit"
                elif is_moving:
                    label = "Moving"
                elif use_pose:
                    label = "Person"
                else:
                    label = "Stand" if is_seated is False else "?"
                cv2.putText(frame, label, (x1, max(12, y1 - 4)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)

            for person_index, person_keypoints in enumerate(keypoints):
                person_confidences = (
                    confidences[person_index]
                    if confidences is not None and person_index < len(confidences)
                    else None
                )
                for joint_index, label, color in JOINT_MARKERS:
                    if joint_index >= len(person_keypoints):
                        continue
                    if person_confidences is not None and (
                        joint_index >= len(person_confidences)
                        or person_confidences[joint_index] < KPT_CONF_TH
                    ):
                        continue
                    x, y = person_keypoints[joint_index]
                    point = (round(float(x)), round(float(y)))
                    cv2.circle(frame, point, 5, color, -1)
                    cv2.putText(
                        frame, label, (point[0] + 5, point[1] - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1,
                    )

            for seat, state, detected in seat_rows:
                # 顯示確認後的狀態: 黃色待確認, 紅色占用, 綠色空位
                if state.occupied is None:
                    label, color = "Checking", (0, 200, 255)
                elif state.occupied:
                    label, color = "Occupied", (0, 0, 255)
                else:
                    label, color = "Available", (0, 255, 0)
                x1, y1 = seat["points"][0]
                x2, y2 = seat["points"][2]
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                observation = "Seated" if detected is True else ""
                if detected is None:
                    observation = "Checking area"
                text = f"{seat['id']}: {label} {observation}".rstrip()
                # 若當前結果與確認狀態不同, 額外顯示目標狀態與已等待秒數
                if state.candidate is not None and state.candidate != state.occupied:
                    target = "Occupied" if state.candidate else "Available"
                    text += f" -> {target} {now - state.since:.1f}s"
                cv2.putText(frame, text, (x1, max(18, y1 - 6)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)

            # 7. 只把確認為 False 的座位計入空位, None 不算空位
            available = sum(state.occupied is False for _, state, _ in seat_rows)
            occupied = sum(state.occupied is True for _, state, _ in seat_rows)
            unknown = len(seat_rows) - available - occupied
            cv2.putText(frame, f"Available: {available}/{len(seat_rows)}  Occupied: {occupied}  Checking: {unknown}",
                        (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
            if args.preview_file is not None and now - last_preview_at >= 0.1:
                ok_jpg, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
                if ok_jpg:
                    tmp_jpg = args.preview_file.with_suffix(".jpg.tmp")
                    try:
                        tmp_jpg.write_bytes(buf.tobytes())
                        tmp_jpg.replace(args.preview_file)
                        last_preview_at = now
                    except OSError:
                        pass
            # 8. 顯示結果並處理鍵盤和視窗事件, Q 或 Esc 結束
            if not args.headless:
                cv2.imshow(WINDOW, frame)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), ord("Q"), 27) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                    break
    finally:
        # 即使讀取或辨識發生例外, 也會釋放相機並關閉視窗
        cap.release()
        if not args.headless:
            cv2.destroyAllWindows()
        if live:
            try:
                if latest_snapshot != saved_snapshot:
                    write_temp_seats(latest_snapshot)
            finally:
                if firebase and published:
                    firebase.sync_live_seats(rest, session_id, [], published)
        elif fixed_published:
            firebase.reset_all([seat["id"] for seat in fixed_seats])
        if firebase and rest is not None:
            try:
                firebase.update_heartbeat(rest, "offline")
            except Exception:
                pass


if __name__ == "__main__":
    # 直接執行本檔案時才進入主流程, 匯入函式時不啟動辨識
    try:
        main()
    except (RuntimeError, ValueError, KeyError, TypeError, OSError, ImportError) as exc:
        print(f"錯誤：{exc}")
        raise SystemExit(1)
