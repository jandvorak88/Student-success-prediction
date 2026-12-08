# Import externích knihoven
from sklearn.metrics import accuracy_score
from sklearn.metrics import precision_score
from sklearn.metrics import recall_score
from sklearn.metrics import f1_score
from sklearn.metrics import confusion_matrix
from sklearn.metrics import roc_auc_score

# Třída pro vyhodnocování modelů strojového učení
class ModelEvaluator:

# === 1. VÝPOČET CELKOVÉ ÚSPĚŠNOSTI (Accuracy) ===

    # Výpočet podílu správných predikcí
    def calculate_accuracy(self, y_true, y_pred):
        return accuracy_score(y_true, y_pred)

# === 2. VÝPOČET PRECISION ===

    # Výpočet průměrné přesnosti predikcí jednotlivých tříd
    def calculate_precision(self, y_true, y_pred):
        return precision_score(
            y_true, y_pred, 
            average="macro", 
            zero_division=0
        )

# === 3. VÝPOČET RECALL ===

    # Výpočet průměrné úspěšnosti odhalení
    # skutečných případů jednotlivých tříd
    def calculate_recall(self, y_true, y_pred):
        return recall_score(
            y_true, y_pred, 
            average="macro",
            zero_division=0,
        )

# === 4. VÝPOČET F1-SCORE ===

    # Výpočet průměrného F1-score jednotlivých tříd
    def calculate_f1(self, y_true, y_pred):
        return f1_score(
            y_true, y_pred, 
            average="macro",
            zero_division=0
            )

# === 5. MATICE ZÁMĚN ===

    # Vytvoření matice správných a chybných predikcí
    def calculate_confusion_matrix(self, y_true, y_pred):
        return confusion_matrix(y_true, y_pred, 
            labels=["Dropout", "Enrolled", "Graduate"])

# === 6. VÝPOČET AUC ===

    # Výpočet AUC pro vícetřídovou klasifikaci
    def calculate_auc(self, y_true, y_proba, classes):
        return roc_auc_score(
            y_true,
            y_proba,
            multi_class="ovr",
            average="macro",
            labels=classes
        )