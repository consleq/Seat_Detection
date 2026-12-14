from collections import deque
import unittest
from unittest.mock import Mock

from main import detect_furniture
from pose_seat_detection import evaluate_seat_occupancy, standing_reason


class TablePoseTests(unittest.TestCase):
    def setUp(self):
        self.points = [(0, 0)] * 17
        self.points[0] = (100, 20)
        self.points[5:7] = [(70, 40), (130, 40)]
        self.conf = [float(any(point)) for point in self.points]
        self.person = (50, 0, 150, 135)
        self.table = (30, 90, 200, 180)

    def reason(self, *tables, **kwargs):
        return standing_reason(self.points, self.conf, person_box=self.person,
                               table_boxes=tables, **kwargs)

    def test_front_threshold_and_table_selection(self):
        self.assertTrue(self.reason(self.table).startswith("步驟 6"))
        self.assertIsNone(self.reason())
        self.assertIsNone(self.reason((160, 90, 300, 200), (30, 210, 200, 300)))
        self.assertIsNone(self.reason(self.table, (30, 65, 200, 150)))

    def test_side_bowing_and_unreliable_points(self):
        self.points[0] = (65, 20)
        self.assertIsNone(self.reason(self.table))
        self.points[0] = (100, 38)
        self.assertIsNone(self.reason(self.table))
        self.points[0] = (100, 20)
        self.conf[5] = 0.1
        self.assertIsNone(self.reason(self.table))

    def test_existing_rules_have_priority(self):
        self.assertTrue(self.reason(self.table, moving=True).startswith("步驟 1"))
        self.points[11], self.points[13] = (80, 85), (80, 130)
        self.conf[11] = self.conf[13] = 1
        self.assertTrue(self.reason(self.table).startswith("步驟 5"))
        self.points[13] = (95, 86)
        self.assertIsNone(self.reason(self.table))

    def test_median_and_expiry(self):
        history = deque()
        for now in (0, 0.1):
            self.reason((30, 60, 200, 120), ratio_history=history, now=now)
        self.assertIsNone(self.reason(self.table, ratio_history=history, now=0.2))
        self.assertTrue(self.reason(self.table, ratio_history=history, now=1.5))
        self.assertIsNone(self.reason(ratio_history=history, now=1.6))

    def test_two_people_only_one_behind_table(self):
        reasons = []
        other = [(x + 250, y) for x, y in self.points]
        seat = {"points": [(50, 70), (150, 70), (150, 135), (50, 135)]}
        observations, seated = evaluate_seat_occupancy(
            [seat], [self.person, (300, 0, 400, 135)], [self.points, other],
            [self.conf, self.conf], standing_reasons=reasons, table_boxes=[self.table],
        )
        self.assertTrue(reasons[0].startswith("步驟 6"))
        self.assertIsNone(reasons[1])
        self.assertEqual(observations, [None])
        self.assertEqual(seated, [False, False])

    def test_single_inference_separates_classes(self):
        model, result = Mock(), Mock()
        model.return_value = [result]
        chair = (15, 15, 90, 100)
        result.boxes.xyxy.cpu.return_value.tolist.return_value = [self.table, chair]
        result.boxes.cls.cpu.return_value.tolist.return_value = [60, 56]
        self.assertEqual(detect_furniture(model, None, 56, 60, 0.35), ([chair], [self.table]))
        model.assert_called_once_with(None, classes=[56, 60], conf=0.35, verbose=False)
        self.assertEqual(detect_furniture(model, None, None, 60, 0.35), ([], [self.table]))


if __name__ == "__main__":
    unittest.main()
