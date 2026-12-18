"""以 YOLO 即時偵測桌椅及人體，判斷座位占用。"""

# argparse 讀取命令列參數
import argparse
from collections import deque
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


WINDOW = "Restaurant Seat Detection"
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
    parser.add_argument("--model", default="yolov8n-pose.pt", help="YOLO 姿勢模型檔案")
    parser.add_argument("--conf", type=float, default=0.4, help="人體偵測信心門檻")
    parser.add_argument("--chair-model", default="yolov8n.pt", help="YOLO 桌椅物件偵測模型檔案")
    parser.add_argument("--chair-conf", type=float, default=0.35, help="桌椅偵測信心門檻")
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
    if not math.isfinite(args.chair_conf) or not 0 < args.chair_conf <= 1:
        parser.error("--chair-conf 必須大於 0 且不超過 1。")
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


def detect_furniture(model, frame, chair_class, table_class, confidence):
    classes = [cid for cid in (chair_class, table_class) if cid is not None]
    chairs, tables = [], []
    if classes:
        result = model(frame, classes=classes, conf=confidence, verbose=False)[0]
        if result.boxes is not None:
            for box, cid in zip(result.boxes.xyxy.cpu().tolist(), result.boxes.cls.cpu().tolist()):
                if cid == chair_class:
                    chairs.append(box)
                elif cid == table_class:
                    tables.append(box)
    return chairs, tables


def main():
    args = parse_args()
    print("正在啟動座位辨識。偵測到站姿時會顯示判定步驟。", flush=True)
    live = args.seats is None
    if live:
        live_seats = LiveSeats()
    else:
        config, fixed_seats, width, height = load_fixed_config(args.seats)
        fixed_states = [SeatState() for _ in fixed_seats]
    motion = PersonMotion(args.movement_threshold)

    from ultralytics import YOLO

    print(f"載入模型 {args.model}（首次使用且本機沒有檔案時，可能需要下載）。")
    model = YOLO(args.model)
    if model.task != "pose" or model.names.get(0) != "person":
        raise ValueError("請使用 class 0 為 person 的 YOLO 姿勢模型，例如 yolov8n-pose.pt。")
    print(f"載入桌椅偵測模型 {args.chair_model}。")
    furniture_model = YOLO(args.chair_model)
    if furniture_model.task != "detect":
        raise ValueError("請使用 YOLO 物件偵測模型，例如 yolov8n.pt。")
    classes = {name: cid for cid, name in furniture_model.names.items()}
    chair_class = classes.get("chair") if live else None
    table_class = classes.get("dining table", classes.get("table"))
    if live and chair_class is None:
        raise ValueError("椅子偵測模型缺少 chair 類別。")
    if table_class is None:
        print("模型缺少 dining table 或 table 類別，略過站姿步驟 6。")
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
        first_frame = True
        previous_standing_reasons = []
        ratio_histories = []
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
            # 5. 在完整畫面偵測人體與姿勢, classes=[0] 限定 person 類別
            # 回傳結果是清單, 單張畫面取第 0 筆
            result = model(frame, classes=[0], conf=args.conf, verbose=False)[0]
            # xyxy 為 [左, 上, 右, 下], 轉到 CPU 後再轉成 Python 清單
            boxes = [] if result.boxes is None else result.boxes.xyxy.cpu().tolist()
            keypoints = ( # 關節點座標, 轉到 CPU 後再轉成 Python 清單
                []
                if result.keypoints is None or result.keypoints.xy is None
                else result.keypoints.xy.cpu().tolist()
            )
            confidences = (
                None
                if result.keypoints is None or result.keypoints.conf is None
                else result.keypoints.conf.cpu().tolist()
            )
            chair_boxes, table_boxes = detect_furniture(
                furniture_model, frame, chair_class, table_class, args.chair_conf,
            )
            now = time.monotonic()
            if live:
                live_seats.update_boxes(chair_boxes, now, width, height)
                seats = [seat.as_seat() for seat in live_seats.seats]
            else:
                seats = fixed_seats
            moving = motion.update(boxes, now)
            ratio_histories = [
                ratio_histories[motion.matches[i]] if i in motion.matches else deque()
                for i in range(len(boxes))
            ]
            standing_reasons = []
            seat_observations, seated = evaluate_seat_occupancy(
                seats, boxes, keypoints, confidences, moving=moving,
                standing_reasons=standing_reasons, table_boxes=table_boxes,
                ratio_histories=ratio_histories, now=now,
            )
            for index, reason in enumerate(standing_reasons):
                previous_index = motion.matches.get(index)
                previous_reason = (
                    previous_standing_reasons[previous_index] if previous_index is not None else None
                )
                if reason == previous_reason:
                    continue
                box = tuple(map(int, boxes[index]))
                person = f"本幀第 {index + 1} 人 {box}"
                if reason is None:
                    posture = "坐姿" if seated[index] else "姿勢未確認"
                    print(f"[姿勢改變] {person}｜站姿 → {posture}｜先前原因：{previous_reason}", flush=True)
                elif previous_reason is None:
                    print(f"[站姿] {person}｜{reason}", flush=True)
                else:
                    print(f"[站姿原因改變] {person}｜{previous_reason} → {reason}", flush=True)
            previous_standing_reasons = standing_reasons
            if first_frame:
                print(f"已完成首張影格辨識，偵測到 {len(boxes)} 人、{len(table_boxes)} 張桌子。", flush=True)
                first_frame = False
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

            for table in table_boxes:
                x1, y1, x2, y2 = map(int, table)
                color = (220, 90, 220)
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 1)
                cv2.line(frame, (x1, y1), (x2, y1), color, 3)
                cv2.putText(frame, "Table", (x1, max(12, y1 - 4)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)

            # 藍框為偵測到坐姿的人，灰框為其餘人。
            for box, is_seated, is_moving, reason in zip(boxes, seated, moving, standing_reasons):
                x1, y1, x2, y2 = map(int, box)
                color = (255, 160, 0) if is_seated else (160, 160, 160)
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2 if is_seated else 1)
                label = "Sit" if is_seated else ("Moving" if is_moving else "Person")
                if reason and not is_moving:
                    label = "Stand"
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
