import unittest

import numpy as np
from ultralytics.engine.results import Results

from live_tracking import LiveSeat, PersonMotion, PersonTracker
from pose_seat_detection import SeatState, evaluate_seat_occupancy
from stable_seats import StableSeat


def detections(*people):
    boxes = np.array([[x, 0, x+40, 100, score, 0] for x, score in people],
                     dtype=np.float32).reshape(-1, 6)
    points = np.ones((len(people), 17, 3), dtype=np.float32)
    points[:, 0, 0] = boxes[:, 0] + 20
    return Results(np.zeros((120, 300, 3), dtype=np.uint8), "test", {0: "person"},
                   boxes=boxes, keypoints=points)


class TrackingTests(unittest.TestCase):
    def test_real_bytetrack_reorder_low_score_and_recovery(self):
        tracker = PersonTracker(0.4)
        a, b = (10, 0.95), (200, 0.95)
        _, ids = tracker.update(detections(a, b))
        self.assertNotIn(None, ids)
        self.assertNotEqual(*ids)
        self.assertEqual(tracker.update(detections(b, a))[1], ids[::-1])
        result, current = tracker.update(detections((200, 0.2), a))
        self.assertEqual(current, ids[:1])
        self.assertEqual(result.keypoints.xy[:, 0, 0].tolist(), [30])
        self.assertEqual(tracker.update(detections())[1], [])
        self.assertEqual(tracker.update(detections(a, b))[1], ids)

    def test_keep_unconfirmed_detections(self):
        tracker = PersonTracker(0.4)
        tracker.update(detections())
        result, ids = tracker.update(detections((10, 0.9)))
        self.assertEqual(ids, [None])
        self.assertEqual(len(result.boxes), 1)

    def test_history_follows_id_not_detection_index(self):
        motion = PersonMotion(0.12)
        a, b = (0, 0, 40, 100), (200, 0, 240, 100)
        _, (first, second) = motion.update([a, b], [1, 2], 0)
        first.ratios.append((0, 4))
        first.record_pose(0, False, False, "stand")
        motion.update([], [], 0.2)
        moving, (other, same) = motion.update([b, (20, 0, 60, 100)], [2, 1], 0.5)
        self.assertEqual(moving, [False, True])
        self.assertIs(first, same)
        self.assertIs(second, other)
        self.assertFalse(other.ratios or other.poses)
        self.assertFalse(same.record_pose(0.5, False, True, "moving"))
        _, (one, two) = motion.update([a, b], [None, None], 0.6)
        self.assertIsNot(one, two)
        motion.update([], [], 6)
        self.assertFalse(motion.histories)


class OccupancyTests(unittest.TestCase):
    def setUp(self):
        self.motion = PersonMotion(0.12)
        self.state = SeatState(occupied=True)
        self.seat = {"points": [(0, 60), (100, 60), (100, 100), (0, 100)]}

    def observe(self, now, people, width=100):
        boxes = [(0, 0, width, 130)] * len(people)
        moving, histories = self.motion.update(boxes, list(people), now)
        poses = []
        for posture in people.values():
            points = [(0, 0)] * 17
            if posture != "unknown":
                points[5], points[11] = (50, 30), (50, 80)
                points[13] = (50, 125 if posture == "stand" else 85)
            poses.append(points)
        observations, _ = evaluate_seat_occupancy(
            [self.seat], boxes, poses, None, histories=histories, moving=moving, now=now)
        self.state.update(observations[0], now, 0.5, 3)
        return observations[0]

    def test_standing_no_longer_blocks_empty_timer(self):
        self.assertIsNone(self.observe(0, {1: "stand"}))
        for now in (0.5, 1.5, 2.5, 3.5):
            self.assertIs(self.observe(now, {1: "stand"}), False)
        self.assertIs(self.state.occupied, False)

    def test_handoff_and_bystander(self):
        self.observe(0, {1: "sit"})
        self.observe(0.5, {1: "stand"})
        for t, people in [(1, {1: "stand", 2: "sit"}), (1.5, {2: "sit", 1: "stand"})]:
            self.assertIs(self.observe(t, people), True)
            self.assertIs(self.state.occupied, True)

    def test_threshold_short_and_long_occlusion(self):
        self.assertIs(self.observe(0, {1: "unknown"}, 24), False)
        self.assertIsNone(self.observe(1, {1: "unknown"}, 25))
        self.observe(3, {1: "unknown"}, 25)
        self.assertIs(self.state.occupied, True)
        self.observe(4, {1: "unknown"}, 25)
        self.assertIsNone(self.state.occupied)
        local = LiveSeat("S01", (0, 60, 100, 100), 4, state=self.state)
        stable = StableSeat("S01", 4, local.box, True)
        stable.observe(local, 4)
        self.assertEqual(stable.status, "checking")


if __name__ == "__main__":
    unittest.main()
