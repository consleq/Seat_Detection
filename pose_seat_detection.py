"""YOLO pose keypoint helpers and the standalone camera demo."""

from dataclasses import dataclass
from statistics import median

import numpy as np


KPT_CONF_TH = 0.4
STAND_KNEE_ANGLE = 160
STAND_THIGH_RATIO = 0.8
# 脖子到膝蓋距離 / 脖子到髖部距離 >= 此值視為站姿（坐姿約 1.0~1.3，站姿約 1.8~2.0）
STAND_NECK_KNEE_RATIO = 1.8
# 覆蓋率 = 人體框與座位框的交集面積 ÷ 座位框面積。
IOU_THRESHOLD = 0.25

# 	人體框與座位框交集面積占座位面積的最低比例
PERSON_OVERLAP_THRESHOLD = 0.25
# 座位連續無法判定時，先保留上次確認的狀態，達此秒數後轉為確認中（Checking）。
OCCLUSION_GRACE_SECONDS = 3.0

SEATED_KNEE_HEIGHT_RATIO = 0.45
STAND_HEAD_TABLE_RATIO = 3.5
RATIO_WINDOW_SECONDS = 1.0


def compute_iou(box_a, box_b):
    """計算兩個 xyxy 框的 IoU。"""
    ix1 = max(box_a[0], box_b[0])
    iy1 = max(box_a[1], box_b[1])
    ix2 = min(box_a[2], box_b[2])
    iy2 = min(box_a[3], box_b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter == 0:
        return 0.0
    area_a = (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])
    area_b = (box_b[2] - box_b[0]) * (box_b[3] - box_b[1])
    return inter / (area_a + area_b - inter)


def seat_overlap_ratio(person_box, seat_box_):
    """回傳人體框與座位框的交集面積 / 座位面積（0~1）。"""
    ix1 = max(person_box[0], seat_box_[0])
    iy1 = max(person_box[1], seat_box_[1])
    ix2 = min(person_box[2], seat_box_[2])
    iy2 = min(person_box[3], seat_box_[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    seat_area = (seat_box_[2] - seat_box_[0]) * (seat_box_[3] - seat_box_[1])
    if inter == 0 or seat_area <= 0:
        return 0.0
    return inter / seat_area


def joint_angle(a, b, c):
    """回傳以 b 為頂點的 a-b-c 夾角（度）。"""
    ba = np.array(a) - np.array(b)
    bc = np.array(c) - np.array(b)
    denom = np.linalg.norm(ba) * np.linalg.norm(bc)
    if denom == 0:
        return 0.0
    cos = np.clip(np.dot(ba, bc) / denom, -1.0, 1.0)
    return float(np.degrees(np.arccos(cos)))


def is_standing_by_neck_knee(kpts, conf, ratio_th=STAND_NECK_KNEE_RATIO):
    """以脖子到膝蓋的距離判斷站姿。

    脖子取左右肩中點。坐姿時膝蓋與髖部約同高，脖子到膝蓋的距離
    約等於軀幹長；站姿時則約為軀幹長加大腿長。
    以「脖子到膝蓋距離 / 脖子到髖部距離」正規化，避免受遠近影響。
    任一側膝蓋達門檻即視為站姿；關節點不可信時回傳 False。
    """

    def ok(index):
        return conf is None or (index < len(conf) and conf[index] >= KPT_CONF_TH)

    if len(kpts) <= 14 or not (ok(5) and ok(6)):
        return False
    neck = (np.array(kpts[5], dtype=float) + np.array(kpts[6], dtype=float)) / 2

    visible_hips = [np.array(kpts[h], dtype=float) for h in (11, 12) if ok(h)]
    if not visible_hips:
        return False
    torso = np.linalg.norm(np.mean(visible_hips, axis=0) - neck)
    if torso <= 0:
        return False

    for knee in (13, 14):
        if not ok(knee):
            continue
        neck_knee = np.linalg.norm(np.array(kpts[knee], dtype=float) - neck)
        if neck_knee / torso >= ratio_th:
            return True
    return False


def frontal_table_ratio(kpts, conf, person_box, table_boxes):
    """下半身被遮擋時，以桌框上緣估算正面鼻子到桌面與鼻子到肩膀的垂直距離比。"""
    def visible(i):
        return (
            i < len(kpts) and any(kpts[i])
            and (conf is None or (i < len(conf) and conf[i] >= KPT_CONF_TH))
        )

    if person_box is None or not all(visible(i) for i in (0, 5, 6)):
        return None
    # 任一側已能判讀髖膝，就沿用原有判斷，避免推翻坐姿。
    if any(visible(h) and visible(k) for h, k in ((11, 13), (12, 14))):
        return None

    nose_x, nose_y = kpts[0]
    left, right = sorted((kpts[5][0], kpts[6][0]))
    shoulder_y = (kpts[5][1] + kpts[6][1]) / 2
    gap = shoulder_y - nose_y
    width = right - left
    # 排除偏側面、雙肩重疊，以及低頭造成分母過小的情形。
    if not left < nose_x < right or width < gap or gap < max(4, 0.15 * width):
        return None

    center_x = (left + right) / 2
    # 僅考慮肩膀下方且與人體相接的桌框，優先取由上往下遇到的第一張桌子。
    table_y = min((
        y1 for x1, y1, x2, y2 in table_boxes
        if x1 <= center_x <= x2 and shoulder_y < y1 <= person_box[3] + 0.25 * gap
        and y2 > y1
    ), default=None)
    return None if table_y is None else (table_y - nose_y) / gap


def is_standing(kpts, conf, person_box=None, chair_box=None, chest_outside=False, *, moving=False,
                table_boxes=()):
    """先檢查移動，再依姿勢關節及胸口位置判斷站姿。"""
    return standing_reason(kpts, conf, chest_outside=chest_outside, moving=moving,
                           person_box=person_box, table_boxes=table_boxes) is not None


def standing_reason(kpts, conf, *, chest_outside=False, moving=False, person_box=None,
                    table_boxes=(), ratio_history=None, now=None):
    """回傳第一個符合的站姿條件。"""
    # 1. 正在移動的人直接判為站姿。
    if moving:
        return "步驟 1：人體框中心位移達門檻"
    def ok(index):
        return (index < len(kpts) and any(kpts[index])
                and (conf is None or (index < len(conf) and conf[index] >= KPT_CONF_TH)))

    sides = ((11, 13, 15, 5), (12, 14, 16, 6))

    # 2. 膝蓋角度(hip, knee, ankle)：任一側腿成一直線才繼續確認距離比
    #    （坐著把腿伸直時角度也會成一直線，所以不能單憑角度判定站姿）
    leg_straight = any(
        ok(hip) and ok(knee) and ok(ankle)
        and joint_angle(kpts[hip], kpts[knee], kpts[ankle]) >= STAND_KNEE_ANGLE
        for hip, knee, ankle, _ in sides
    )

    # 3. 脖子到膝蓋 / 脖子到髖部距離比
    if leg_straight and is_standing_by_neck_knee(kpts, conf):
        return f"步驟 2–3：膝角 ≥ {STAND_KNEE_ANGLE}°，且脖子到膝蓋與脖子到髖部的距離比 ≥ {STAND_NECK_KNEE_RATIO}"

    # 4. 胸口位置(胸口是否不在對應的座位 ROI 內，由呼叫端算好傳入)
    if chest_outside:
        return "步驟 4：胸口在座位 ROI 外"

    # 5. 大腿與軀幹比例
    for hip, knee, _, shoulder in sides:
        if not (ok(hip) and ok(knee)):
            continue
        if ok(shoulder):
            torso = abs(kpts[hip][1] - kpts[shoulder][1])
            thigh_v = kpts[knee][1] - kpts[hip][1]
            if torso > 0 and thigh_v / torso >= STAND_THIGH_RATIO:
                return f"步驟 5：大腿垂直長度與軀幹長度的比例 ≥ {STAND_THIGH_RATIO}"

    # 6. 前面條件均未命中才使用正面遮擋判斷；沒有當幀證據時不沿用舊值。
    ratio = frontal_table_ratio(kpts, conf, person_box, table_boxes)
    if ratio is not None:
        if ratio_history is not None and now is not None:
            ratio_history.append((now, ratio))
            while ratio_history and now - ratio_history[0][0] > RATIO_WINDOW_SECONDS:
                ratio_history.popleft()
            ratio = median(value for _, value in ratio_history)
        if ratio >= STAND_HEAD_TABLE_RATIO:
            return f"步驟 6：正面頭到桌面與頭到肩膀的距離比 ≥ {STAND_HEAD_TABLE_RATIO}"
    return None


def seat_box(points):
    """四邊形座位 ROI 的外接矩形 (x1, y1, x2, y2)。"""
    x1, y1 = points[0]
    x2, y2 = points[2]
    return (x1, y1, x2, y2)


def seated_hip(kpts, conf):
    """肩在髖部上方且膝蓋接近髖部高度時，回傳髖部中心。"""
    def reliable(index):
        return (
            index < len(kpts)
            and (conf is None or (index < len(conf) and conf[index] >= KPT_CONF_TH))
            and any(kpts[index])
        )

    for shoulder, hip, knee in ((5, 11, 13), (6, 12, 14)):
        if not all(reliable(joint) for joint in (shoulder, hip, knee)):
            continue
        torso_height = kpts[hip][1] - kpts[shoulder][1]
        knee_offset = abs(kpts[knee][1] - kpts[hip][1])
        if torso_height > 0 and knee_offset <= torso_height * SEATED_KNEE_HEIGHT_RATIO:
            hips = [kpts[joint] for joint in (11, 12) if reliable(joint)]
            return tuple(np.mean(hips, axis=0))
    return None


def evaluate_seat_occupancy(seats, boxes, keypoints, confidences, *, moving=None, standing_reasons=None,
                            table_boxes=(), histories=None, now=None):
    """先排除移動與站姿，再以坐姿髖部中心判斷逐席占用（True 坐著、None 確認中、False 無人）。"""
    seat_boxes = [seat_box(seat["points"]) for seat in seats]
    observations = [False] * len(seats)
    seated = []
    for index, person_box in enumerate(boxes):
        kpts = keypoints[index] if index < len(keypoints) else []
        conf = (
            confidences[index]
            if confidences is not None and index < len(confidences) else None
        )
        is_moving = bool(moving[index]) if moving is not None and index < len(moving) else False
        history = histories[index] if histories is not None else None
        reason = standing_reason(
            kpts, conf, moving=is_moving, person_box=person_box, table_boxes=table_boxes,
            ratio_history=history.ratios if history is not None else None, now=now,
        )
        if standing_reasons is not None:
            standing_reasons.append(reason)
        # 2. 非站姿才以肩、髖、膝幾何檢查坐姿並取得髖部中心
        hip = seated_hip(kpts, conf) if reason is None else None
        seated.append(hip is not None)
        # 同一人持續站立或移動時，不能只靠覆蓋座位來阻止空位計時。
        if history is not None and history.record_pose(now, hip is not None, is_moving, reason):
            continue
        overlaps = [seat_overlap_ratio(person_box, box) for box in seat_boxes]
        candidates = [
            seat_index
            for seat_index, (x1, y1, x2, y2) in enumerate(seat_boxes)
            if hip is not None and x1 <= hip[0] <= x2 and y1 <= hip[1] <= y2
        ]
        if candidates:
            seat_index = max(candidates, key=overlaps.__getitem__)
            observations[seat_index] = True
            continue
        for seat_index, overlap in enumerate(overlaps):
            if overlap >= PERSON_OVERLAP_THRESHOLD and observations[seat_index] is False:
                observations[seat_index] = None
    return observations, seated


@dataclass
class SeatState:
    """追蹤座位占用狀態，並以持續時間避免短暫誤判。"""

    occupied: bool | None = None
    candidate: bool | None = None
    since: float = 0.0
    uncertain_since: float | None = None

    def update(self, detected, now, occupy_seconds, empty_seconds):
        if self.candidate != detected:
            self.candidate = detected
            self.since = now
        if detected is None:
            if self.uncertain_since is None:
                self.uncertain_since = now
            if now - self.uncertain_since >= OCCLUSION_GRACE_SECONDS:
                self.occupied = None
            return
        self.uncertain_since = None
        required = occupy_seconds if detected else empty_seconds
        if now - self.since >= required:
            self.occupied = detected


def run_standalone_demo():
    """保留此檔案原本的即時相機椅子占用示範。"""
    import cv2
    from ultralytics import YOLO

    det_model = YOLO("yolov8n.pt")
    pose_model = YOLO("yolov8n-pose.pt")
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not cap.isOpened():
        raise RuntimeError("無法開啟攝影機")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                raise RuntimeError("無法讀取畫面")

            det_result = det_model(frame, classes=[0], conf=0.35, verbose=False)[0]
            pose_result = pose_model(frame, conf=0.4, verbose=False)[0]
            chair_boxes = (
                det_result.boxes.xyxy.cpu().numpy()
                if det_result.boxes is not None else []
            )
            occupied = [False] * len(chair_boxes)
            seated_boxes = []

            if pose_result.boxes is not None and len(pose_result.boxes) > 0:
                person_boxes = pose_result.boxes.xyxy.cpu().numpy()
                keypoints = (
                    pose_result.keypoints.xy.cpu().numpy()
                    if pose_result.keypoints is not None
                    and pose_result.keypoints.xy is not None else None
                )
                keypoint_conf = (
                    pose_result.keypoints.conf.cpu().numpy()
                    if pose_result.keypoints is not None
                    and pose_result.keypoints.conf is not None else None
                )

                for person_idx, person_box in enumerate(person_boxes):
                    if keypoints is not None:
                        conf = (
                            keypoint_conf[person_idx]
                            if keypoint_conf is not None else None
                        )
                        related_chair = max(
                            chair_boxes,
                            key=lambda chair: compute_iou(person_box, chair),
                            default=None,
                        )
                        if is_standing(
                            keypoints[person_idx], conf, person_box, related_chair
                        ):
                            x1, y1, x2, y2 = map(int, person_box)
                            cv2.rectangle(frame, (x1, y1), (x2, y2), (160, 160, 160), 1)
                            continue
                    seated_boxes.append(person_box)

            for person_box in seated_boxes:
                best_iou = 0.0
                best_chair = -1
                for index, chair in enumerate(chair_boxes):
                    iou = compute_iou(person_box, chair)
                    if iou > best_iou:
                        best_iou = iou
                        best_chair = index
                x1, y1, x2, y2 = map(int, person_box)
                cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)
                if best_chair >= 0 and best_iou >= IOU_THRESHOLD:
                    occupied[best_chair] = True
                    cv2.putText(
                        frame, f"IoU {best_iou:.2f}",
                        (x1, min(frame.shape[0] - 5, y2 + 15)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 0, 0), 1,
                    )

            available_count = 0
            for index, chair in enumerate(chair_boxes):
                x1, y1, x2, y2 = map(int, chair)
                color = (0, 0, 255) if occupied[index] else (0, 255, 0)
                status = "Occupied" if occupied[index] else "Available"
                available_count += not occupied[index]
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(
                    frame, f"Chair {index + 1}: {status}",
                    (x1, max(20, y1 - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    color, 2,
                )
            cv2.putText(
                frame, f"Available: {available_count}/{len(chair_boxes)}",
                (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2,
            )
            cv2.imshow("Restaurant Seat Detection", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    run_standalone_demo()
