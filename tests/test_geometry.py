import unittest

from visionforge.geometry import clip_box, iou, suppress_overlaps
from visionforge.schema import Detection


class GeometryTest(unittest.TestCase):
    def test_clipping_and_iou(self):
        self.assertEqual(clip_box((-3, -2, 8, 8), 4, 4), (0, 0, 4, 4))
        self.assertIsNone(clip_box((20, 20, 2, 2), 4, 4))
        self.assertAlmostEqual(iou((0, 0, 10, 10), (5, 5, 10, 10)), 25 / 175)

    def test_nms_keeps_different_classes(self):
        detections = [Detection("cat", .9, (0, 0, 10, 10)), Detection("cat", .8, (1, 1, 10, 10)), Detection("dog", .7, (0, 0, 10, 10))]
        self.assertEqual([d.label for d in suppress_overlaps(detections, .4)], ["cat", "dog"])


if __name__ == "__main__":
    unittest.main()

