# Import standardních knihoven
import unittest

# Import vlastních tříd
from data_loader import DataLoader
from data_preprocessor import DataPreprocessor

# Třída pro testování předzpracování dat
class TestDataPreprocessor(unittest.TestCase):

# === 1. PŘÍPRAVA DAT PRO TESTOVÁNÍ ===
    def setUp(self):

        loader = DataLoader("data/data.csv")
        self.data = loader.load_data()

        self.preprocessor = DataPreprocessor("Target")

# === 2. TEST ODDĚLENÍ VSTUPNÍCH A CÍLOVÝCH PROMĚNNÝCH ===
    def test_split_features_target(self):

        X, y = self.preprocessor.split_features_target(self.data)

        self.assertEqual(X.shape[1], 36)
        self.assertEqual(len(y), 4424)
        self.assertNotIn("Target", X.columns)

# === 3. TEST ROZDĚLENÍ DAT ===
    def test_split_train_test(self):

        X, y = self.preprocessor.split_features_target(self.data)

        X_train, X_test, y_train, y_test = (
            self.preprocessor.split_train_test(X, y)
        )

        self.assertEqual(len(X_train), 3539)
        self.assertEqual(len(X_test), 885)

        self.assertEqual(len(X_train), len(y_train))
        self.assertEqual(len(X_test), len(y_test))

        # Kontrola, že se trénovací a testovací data nepřekrývají
        self.assertTrue(
            X_train.index.intersection(X_test.index).empty
        )

# === 4. TEST TRANSFORMACE DAT ===
    def test_transform(self):

        X, y = self.preprocessor.split_features_target(self.data)

        X_train, X_test, y_train, y_test = (
        self.preprocessor.split_train_test(X, y)
    )

        self.preprocessor.fit(X_train)

        X_train_final = self.preprocessor.transform(X_train)
        X_test_final = self.preprocessor.transform(X_test)

        self.assertEqual(X_train_final.shape[0], len(X_train))
        self.assertEqual(X_test_final.shape[0], len(X_test))