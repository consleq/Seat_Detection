"""Associate detections across frames for the live camera view."""

from collections import deque
from dataclasses import dataclass, field
from math import hypot

from pose_seat_detection import SeatState, compute_iou


CHAIR_GRACE_SECONDS = 3.0
MOTION_WINDOW_SECONDS = 0.5


def match_boxes(previous, current, minimum_iou):
    """Match each detection to at most one previous box, highest overlap first."""
    pairs = []
    for previous_index, old_box in enumerate(previous):
        for current_index, new_box in enumerate(current):
            iou = compute_iou(old_box, new_box)
            if iou >= minimum_iou:
                pairs.append((iou, previous_index, current_index))

    matches = {}
    used = set()
    for _, previous_index, current_index in sorted(pairs, reverse=True):
        if previous_index not in used and current_index not in matches:
            matches[current_index] = previous_index
            used.add(previous_index)
    return matches


@dataclass
class LiveSeat:
    id: str
    box: tuple
    last_evidence: float
    visible: bool = True
    state: SeatState = field(default_factory=SeatState)

    def as_seat(self):
        x1, y1, x2, y2 = self.box
        return {
            "id": self.id,
            "points": [[x1, y1], [x2, y1], [x2, y2], [x1, y2]],
        }


class LiveSeats:
    def __init__(self):
        self.seats = []
        self.next_id = 1

    def update_boxes(self, boxes, now, width, height):
        current = []
        for box in boxes:
            x1, y1, x2, y2 = map(round, box)
            clipped = (
                max(0, x1), max(0, y1), min(width - 1, x2), min(height - 1, y2)
            )
            if clipped[0] < clipped[2] and clipped[1] < clipped[3]:
                current.append(clipped)

        matches = match_boxes([seat.box for seat in self.seats], current, 0.35)
        for seat in self.seats:
            seat.visible = False
        for index, box in enumerate(current):
            if index in matches:
                seat = self.seats[matches[index]]
                seat.box = box
                seat.last_evidence = now
                seat.visible = True
            else:
                self.seats.append(LiveSeat(f"seat_{self.next_id}", box, now))
                self.next_id += 1

    def update_occupancy(self, observations, now, occupy_seconds, empty_seconds):
        active = []
        for seat, observation in zip(self.seats, observations):
            if observation is True:
                seat.last_evidence = now
            if not seat.visible and observation is not True:
                observation = None
            seat.state.update(observation, now, occupy_seconds, empty_seconds)
            if now - seat.last_evidence < CHAIR_GRACE_SECONDS:
                active.append((seat, observation))
        self.seats = [seat for seat, _ in active]
        return active


# 每個人體 ID 保留最近幾秒的移動軌跡與姿勢紀錄。超過此時間未出現就清除該 ID 的歷史。
HISTORY_SECONDS = 15.0
# 同一 ID 持續站立或移動達此秒數後，忽略此人的座位覆蓋，讓空位計時可以進行。
NON_SEATED_SECONDS = 0.5


class PersonTracker:
    """Align ByteTrack IDs with the original pose rows, including new detections."""

    def __init__(self, confidence):
        from ultralytics.trackers.byte_tracker import BYTETracker
        from ultralytics.utils import YAML, IterableSimpleNamespace
        from ultralytics.utils.checks import check_yaml

        cfg = IterableSimpleNamespace(**YAML.load(check_yaml("bytetrack.yaml")))
        cfg.track_buffer = 150
        cfg.track_high_thresh = cfg.new_track_thresh = confidence
        self.low = cfg.track_low_thresh = min(cfg.track_low_thresh, confidence)
        self.confidence = confidence
        self.tracker = BYTETracker(cfg)

    def reset(self):
        self.tracker.reset()

    def update(self, result):
        detections = result.boxes.cpu().numpy()
        # Low scores can recover a track but never assert occupancy.
        tracks = self.tracker.update(detections)
        ids = {int(row[-1]): int(row[4]) for row in tracks}
        keep = (detections.conf >= self.confidence).nonzero()[0].tolist()
        return result[keep], [ids.get(i) for i in keep]


@dataclass
class PersonHistory:
    trajectory: deque = field(default_factory=deque)
    poses: deque = field(default_factory=deque)
    ratios: deque = field(default_factory=deque)
    non_seated_since: float | None = None

    def record_pose(self, now, seated, moving, reason):
        """Record this observation and report sustained standing or motion."""
        posture = "Sit" if seated else "Moving" if moving else "Stand" if reason else "Unknown"
        if not reason:
            self.non_seated_since = None
        elif self.non_seated_since is None or not self.poses or now - self.poses[-1][0] > 1:
            self.non_seated_since = now
        self.poses.append((now, posture, reason))
        while self.poses and now - self.poses[0][0] > HISTORY_SECONDS:
            self.poses.popleft()
        return self.non_seated_since is not None and now - self.non_seated_since >= NON_SEATED_SECONDS


class PersonMotion:
    def __init__(self, threshold):
        self.threshold = threshold
        self.histories = {}

    def update(self, boxes, track_ids, now):
        self.histories = {
            tid: h for tid, h in self.histories.items()
            if now - h.trajectory[-1][0] <= HISTORY_SECONDS
        }
        for missing in self.histories.keys() - set(track_ids):
            self.histories[missing].non_seated_since = None
        histories = []
        moving = []
        for tid, (x1, y1, x2, y2) in zip(track_ids, boxes, strict=True):
            history = self.histories.get(tid)
            if history is None:
                history = PersonHistory()
                if tid is not None:
                    self.histories[tid] = history
            path = history.trajectory
            x, y, height = (x1 + x2) / 2, (y1 + y2) / 2, y2 - y1
            path.append((now, x, y, height))
            while now - path[0][0] > HISTORY_SECONDS:
                path.popleft()
            previous_time, previous_x, previous_y, previous_height = next(
                (p for p in reversed(path) if now - p[0] >= MOTION_WINDOW_SECONDS), path[0]
            )
            moving.append(
                MOTION_WINDOW_SECONDS / 2 <= now - previous_time <= MOTION_WINDOW_SECONDS * 2
                and hypot(x - previous_x, y - previous_y)
                >= self.threshold * (height + previous_height) / 2
            )
            histories.append(history)
        return moving, histories
