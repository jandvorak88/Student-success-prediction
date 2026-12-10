# Import standardních knihoven
import unittest

# Import vlastních tříd
from model_evaluator import ModelEvaluator

# Třída pro testování vyhodnocování modelů
class TestModelEvaluator(unittest.TestCase):

# === 1. PŘÍPRAVA DAT PRO TESTOVÁNÍ ===
    def setUp(self):

        self.evaluator = ModelEvaluator()

        self.y_true = [
            "Dropout",
            "Enrolled",
            "Graduate",
            "Graduate"
        ]

        self.y_pred = [
            "Dropout",
            "Graduate",
            "Graduate",
            "Graduate"
        ]

# === 2. TEST VÝPOČTU ACCURACY ===
    def test_accuracy(self):

        accuracy = self.evaluator.calculate_accuracy(
            self.y_true, self.y_pred
        )

        self.assertAlmostEqual(accuracy, 0.75)

# === 3. TEST VÝPOČTU PRECISION ===
    def test_precision(self):

        precision = self.evaluator.calculate_precision(
            self.y_true, self.y_pred
        )

        self.assertAlmostEqual(precision, 5/9)

# === 4. TEST VÝPOČTU RECALL ===
    def test_recall(self):

        recall = self.evaluator.calculate_recall(
            self.y_true, self.y_pred
        )

        self.assertAlmostEqual(recall, 2/3)

# === 5. TEST VÝPOČTU F1-score ===
    def test_f1(self):

        f1 = self.evaluator.calculate_f1(
            self.y_true, self.y_pred
        )

        self.assertAlmostEqual(f1, 0.6)

# === 6. TEST MATICE ZÁMĚN ===
    def test_confusion_matrix(self):

        matrix = self.evaluator.calculate_confusion_matrix(
            self.y_true, self.y_pred
        )

        expected_matrix = [
            [1,0,0],
            [0,0,1],
            [0,0,2]
        ]

        self.assertEqual(matrix.tolist(), expected_matrix)

# === 7. TEST METRIKY AUC ===
    def test_auc(self):

        y_true = ["Dropout", "Enrolled", "Graduate"]

        probabilities = [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0]
        ]

        classes = ["Dropout", "Enrolled", "Graduate"]

        auc = self.evaluator.calculate_auc(
            y_true, probabilities, classes
        )

        self.assertAlmostEqual(auc, 1.0)