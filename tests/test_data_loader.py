# Import standardních knihoven
import unittest

# Import vlastních tříd
from data_loader import DataLoader

# Třída pro testování načítání dat
class TestDataLoader(unittest.TestCase):

# === 1. PŘÍPRAVA DAT PRO TESTOVÁNÍ ===
    def setUp(self):
        loader = DataLoader("data/data.csv")
        self.data = loader.load_data()

# === 2. TEST POČTU NAČTENÝCH STUDENTŮ ===
    def test_student_count(self):
        self.assertEqual(len(self.data), 4424)

# === 3. TEST EXISTENCE CÍLOVÉ PROMĚNNÉ ===
    def test_target_column(self):
        self.assertIn("Target", self.data.columns)

# === 4. TEST NEEXISTUJÍCÍHO SOUBORU ===
    def test_invalid_file_path(self):

        loader = DataLoader("data/neexistujici.csv")

        with self.assertRaises(FileNotFoundError):
            loader.load_data()