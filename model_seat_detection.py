"""使用自訓練的 seated / standing 偵測模型判斷座位占用。

找人交給 COCO 偵測模型（yolov8n.pt，對背影、遮擋較穩），
坐姿 / 站姿交給自訓練模型，兩者以框的重疊配對，
再用最近幾幀的多數決穩定結果。
"""

from collections import deque

from live_tracking import match_boxes
from pose_seat_detection import PERSON_OVERLAP_THRESHOLD, seat_box, seat_overlap_ratio


# 訓練資料可能用 seated 或 sitting 命名，sleeping 也算坐在位子上。
SEATED_NAMES = {"seated", "sitting", "sleeping"}
STANDING_NAMES = {"standing"}
# 坐姿人體框中，髖部大約落在由上往下 60% 的高度。
HIP_HEIGHT_RATIO = 0.6
DEFAULT_IMGSZ = 640
# 坐姿模型的框至少有這個比例落在 COCO 人體框內，才算是同一個人。
POSTURE_COVER_THRESHOLD = 0.5
# 坐姿以最近幾秒的多數決決定，避免一幀坐一幀站地跳動。
POSTURE_WINDOW_SECONDS = 1.5
# 兩個椅子框的交集 / 較小框面積超過此值，視為同一張椅子。
CHAIR_DUPLICATE_THRESHOLD = 0.6
# 人體框高度 <= 座位框高度 x 此值，且髖部落在座位框內，就視為坐在該座位上。
# 坐著的人框高約為椅子框的 1~1.4 倍；站在椅子旁的人通常是 2 倍以上。
SEATED_HEIGHT_RATIO = 1.6
# 框的下緣離畫面底部這麼近（像素）時，視為被畫面切掉，量不到真正高度。
EDGE_MARGIN = 3
# 椅子框高度小於畫面高度的這個比例就略過：太遠的椅子框不穩，也看不清有沒有人坐。
MIN_CHAIR_HEIGHT_RATIO = 0.06


def posture_classes(names):
    """從模型的類別名稱找出坐姿與站姿的 class id。"""
    seated = [i for i, name in names.items() if str(name).lower() in SEATED_NAMES]
    standing = [i for i, name in names.items() if str(name).lower() in STANDING_NAMES]
    if not seated:
        raise ValueError(
            f"模型類別 {dict(names)} 中沒有 seated / sitting，請確認是否為座位姿勢模型。"
        )
    return seated, standing


def model_imgsz(model):
    """回傳模型訓練時的輸入尺寸，讀不到時用 640。"""
    ckpt = getattr(model, "ckpt", None) or {}
    imgsz = (ckpt.get("train_args") or {}).get("imgsz", DEFAULT_IMGSZ)
    if isinstance(imgsz, (list, tuple)):
        imgsz = max(imgsz)
    return int(imgsz)


def _intersection(box_a, box_b):
    w = min(box_a[2], box_b[2]) - max(box_a[0], box_b[0])
    h = min(box_a[3], box_b[3]) - max(box_a[1], box_b[1])
    return max(0.0, w) * max(0.0, h)


def _area(box):
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def assign_postures(person_boxes, posture_boxes, posture_cls, posture_scores, seated_ids):
    """替每個 COCO 人體框找坐姿模型的結果：True 坐、False 站、None 沒配到。"""
    labels = []
    for person in person_boxes:
        best, best_score = None, 0.0
        for box, cls, score in zip(posture_boxes, posture_cls, posture_scores):
            area = _area(box)
            if area <= 0:
                continue
            cover = _intersection(person, box) / area
            if cover >= POSTURE_COVER_THRESHOLD and cover * score > best_score:
                best, best_score = cls in seated_ids, cover * score
        labels.append(best)
    return labels


class PostureSmoother:
    """以框的重疊追蹤同一個人，坐姿取最近 POSTURE_WINDOW_SECONDS 秒的多數決。"""

    def __init__(self, window=POSTURE_WINDOW_SECONDS):
        self.window = window
        self.boxes = []
        self.histories = []

    def update(self, boxes, labels, now):
        matches = match_boxes(self.boxes, boxes, 0.3)
        histories, results = [], []
        for index, label in enumerate(labels):
            history = self.histories[matches[index]] if index in matches else deque()
            history.append((now, label))
            while history and now - history[0][0] > self.window:
                history.popleft()
            votes = [vote for _, vote in history if vote is not None]
            if not votes:
                results.append(None)
            else:
                seated_votes = sum(votes)
                if seated_votes * 2 == len(votes):
                    results.append(votes[-1])
                else:
                    results.append(seated_votes * 2 > len(votes))
            histories.append(history)
        self.boxes = list(boxes)
        self.histories = histories
        return results


def dedupe_boxes(boxes, scores, threshold=CHAIR_DUPLICATE_THRESHOLD):
    """同一張椅子被框兩次時，只留信心最高的框。"""
    kept = []
    for index in sorted(range(len(boxes)), key=lambda i: scores[i], reverse=True):
        box = boxes[index]
        if all(
            _intersection(box, other) / max(1e-6, min(_area(box), _area(other))) < threshold
            for other in kept
        ):
            kept.append(box)
    return kept


def hip_anchor(person_box):
    """以坐姿人體框估計髖部位置（水平中心、由上往下 60%）。"""
    x1, y1, x2, y2 = person_box
    return (x1 + x2) / 2, y1 + (y2 - y1) * HIP_HEIGHT_RATIO


def fits_in_seat(person_box, seat_boxes, frame_height=None, ratio=SEATED_HEIGHT_RATIO):
    """髖部落在某座位框內，且人體框不比該座位框高太多。

    靠近鏡頭的人和椅子常被畫面底部切掉，量到的高度不準，
    這時只檢查髖部是否在座位框內。
    """
    hx, hy = hip_anchor(person_box)
    height = person_box[3] - person_box[1]

    def cut_off(box):
        return frame_height is not None and box[3] >= frame_height - EDGE_MARGIN

    for x1, y1, x2, y2 in seat_boxes:
        if not (x1 <= hx <= x2 and y1 <= hy <= y2):
            continue
        if cut_off(person_box) or cut_off((x1, y1, x2, y2)) or height <= (y2 - y1) * ratio:
            return True
    return False


def drop_small_boxes(boxes, scores, frame_height, ratio=MIN_CHAIR_HEIGHT_RATIO):
    """去掉太小（太遠）的椅子框。"""
    kept = [(b, s) for b, s in zip(boxes, scores) if b[3] - b[1] >= frame_height * ratio]
    return [b for b, _ in kept], [s for _, s in kept]


def evaluate_seat_occupancy_by_class(seats, boxes, seated_flags, frame_height=None):
    """回傳逐席觀察（坐著 True、持續確認 None、無人 False）和逐人坐姿。

    seated_flags 每人一個值：True 坐、False 站、None 不確定。
    - 坐姿的人：髖部估計點落在座位框內，或與座位框重疊達門檻，
      取重疊最多的座位判為有人坐。
    - 站姿或不確定的人：只要和座位重疊達門檻，該座位標成「確認中」，
      不直接判為占用也不判為空位（例如有人站在位子旁邊）。
    """
    seat_boxes = [seat_box(seat["points"]) for seat in seats]
    observations = [False] * len(seats)
    seated = list(seated_flags)
    standing_boxes = []
    for index, person_box in enumerate(boxes):
        overlaps = [seat_overlap_ratio(person_box, box) for box in seat_boxes]
        if seated[index] is not True and fits_in_seat(person_box, seat_boxes, frame_height):
            # 腿被椅子或桌子擋住時，模型常把坐著的人判成站姿；
            # 人在椅子裡且高度和椅子差不多，改判為坐姿。
            seated[index] = True
        is_seated = seated[index]
        if is_seated is not True:
            standing_boxes.append(overlaps)
            continue
        hx, hy = hip_anchor(person_box)
        candidates = [
            seat_index
            for seat_index, (x1, y1, x2, y2) in enumerate(seat_boxes)
            if (x1 <= hx <= x2 and y1 <= hy <= y2)
            or overlaps[seat_index] >= PERSON_OVERLAP_THRESHOLD
        ]
        if candidates:
            observations[max(candidates, key=overlaps.__getitem__)] = True
    for overlaps in standing_boxes:
        for seat_index, overlap in enumerate(overlaps):
            if overlap >= PERSON_OVERLAP_THRESHOLD and observations[seat_index] is False:
                observations[seat_index] = None
    return observations, seated
