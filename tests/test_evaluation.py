import unittest

from visionforge.evaluation import evaluate
from visionforge.schema import Detection


class EvaluationTest(unittest.TestCase):
    def test_duplicate_prediction_counts_false_positive(self):
        truth = [Detection("cat", 1, (0, 0, 10, 10))]
        predictions = [Detection("cat", .9, (0, 0, 10, 10)), Detection("cat", .7, (0, 0, 10, 10))]
        score = evaluate(predictions, truth)
        self.assertEqual((score["tp"], score["fp"], score["fn"]), (1, 1, 0))
        self.assertEqual(score["precision"], .5)

    def test_wrong_class_and_empty_predictions(self):
        truth = [Detection("cat", 1, (0, 0, 10, 10))]
        self.assertEqual(evaluate([Detection("dog", .9, (0, 0, 10, 10))], truth)["tp"], 0)
        self.assertEqual(evaluate([], truth)["recall"], 0)


if __name__ == "__main__":
    unittest.main()

