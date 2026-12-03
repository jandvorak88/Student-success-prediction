# Import externích knihoven
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay
import pandas as pd

# Třída pro grafické zobrazení výsledků modelů
class ResultVisualizer:

# === 1. ZOBRAZENÍ MATICE ZÁMĚN ===
    def plot_confusion_matrix(self, matrix, model_name):
        
        display = ConfusionMatrixDisplay(
            confusion_matrix=matrix, 
            display_labels=["Dropout", "Enrolled", "Graduate"]
        )

        display.plot(cmap="Blues")
        plt.title(model_name)

# === 2. POROVNÁNÍ HODNOTICÍCH METRIK ===
    def plot_metrics_comparison(self, results):

        # Převod slovníku na tabulku a hodnot na procenta
        data = pd.DataFrame(results) * 100

         # Vytvoření sloupcového grafu
        data.plot(kind="bar", figsize=(10, 6), rot=0)

        # Nastavení vzhledu a formátování grafu
        plt.title("Porovnání modelů strojového učení")
        plt.ylabel("Úspěšnost [%]")
        plt.ylim(0,100)
        plt.grid(axis="y", alpha=0.3)
        plt.tight_layout()

# === 3. ZOBRAZENÍ VŠECH GRAFŮ ===
    def show(self):
        plt.show()