# Import externích knihoven
import pandas as pd

# Třída pro načítání dat ze souboru CSV
class DataLoader:
    def __init__(self, file_path):      # Konstruktor - uloží cestu k souboru
        self.file_path = file_path

    def load_data(self):                # Načte CSV soubor a vrátí tabulku dat
        data = pd.read_csv(self.file_path, sep=";")
        return data