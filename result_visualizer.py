# Import externích knihoven
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay
import pandas as pd
from sklearn.metrics import roc_curve, auc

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

# === 4. VYKRESLENÍ ROC KŘIVEK ===

    def plot_roc_curves(self, y_true, y_proba, classes, model_name):
        plt.figure(figsize=(8, 6))

        # Vykreslení ROC křivky pro každou cílovou třídu
        for i, class_name in enumerate(classes):
            y_binary = (y_true == class_name)

            fpr, tpr, _ = roc_curve(y_binary, y_proba[:, i])
            roc_auc = auc(fpr, tpr)

            plt.plot(fpr, tpr,
                     label=f"{class_name} (AUC = {roc_auc:.2f})")

        # Referenční čára náhodného klasifikátoru
        plt.plot([0, 1], [0, 1], "k--", label="Náhodný klasifikátor")

        # Nastavení vzhledu grafu
        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.title(f"ROC křivky - {model_name}")
        plt.legend(loc="lower right")
        plt.grid(alpha=0.3)
        plt.tight_layout()

 # === 5. VYKRESLENÍ KŘIVEK UČENÍ ===

    def plot_learning_curve(self, train_sizes, train_scores,
                            val_scores, model_name):

        plt.figure(figsize=(8, 6))

        # Převod podílů trénovacích dat na procenta
        sizes = [size * 100 for size in train_sizes]

        # Vykreslení trénovací a validační křivky
        plt.plot(sizes, train_scores, marker="o",
                 label="Trénování")

        plt.plot(sizes, val_scores, marker="o",
                 label="Validace")

        # Nastavení vzhledu grafu
        plt.xlabel("Množství trénovacích dat [%]")
        plt.ylabel("F1-score")
        plt.title(f"Křivky učení - {model_name}")
        plt.ylim(0, 1.05)
        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()