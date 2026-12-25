import unittest
from demo import test_scores as recorded_scores
from pipeline import average_precision, ndcg_at_k, mutual_information, macro_f1


class EvaluationTests(unittest.TestCase):
    def test_missing_relevant_document(self):
        self.assertAlmostEqual(average_precision([1, 2, 3], {1, 3, 4}), (1 + 2/3)/3)

    def test_ideal_order(self):
        self.assertEqual(ndcg_at_k([2, 1], {1: 1, 2: 3}, 10), 1)

    def test_independence(self):
        self.assertAlmostEqual(mutual_information(5, 5, 5, 5), 0)

    def test_missing_classes(self):
        self.assertAlmostEqual(macro_f1(["positive"], ["positive"]), 1/3)

    def test_recorded_scores(self):
        self.assertEqual([(name, size, round(scores["macro"][2], 3))
                          for name, size, scores in recorded_scores()],
                         [("SVM", 1500, 0.472), ("RoBERTa", 1500, 0.727)])
