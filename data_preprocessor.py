from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder

# Třída pro přípravu dat před trénováním modelu
class DataPreprocessor:
    def __init__(self, target_column):           # Konstruktor - uloží název cílového sloupce
        self.target_column = target_column

        self.categorical_columns = [                   # Seznam kategoriálních proměnných pro One-Hot Encoding                  
                "Marital status",
                "Application mode",
                "Course"]

    def split_features_target(self, data):          # Oddělí vstupní proměnné X od cílové proměnné y
        X = data.drop(columns=[self.target_column])
        y = data[self.target_column]

        return X,y

    def split_train_test(self, X, y):            # Rozdělí data na 80 % trénovacích a 20 % testovacích
        return train_test_split(
            X, y, 
            test_size=0.2,               # 20 % dat na testování
            random_state=42,             # Stejné náhodné rozdělení při každém spuštění
            stratify=y)                  # Zachování poměru jednotlivých tříd

    def fit_encoder(self, X_train):              # Vytvoří a naučí encoder na trénovacích datech
        
        encoder = OneHotEncoder(handle_unknown="ignore")
        encoder.fit(X_train[self.categorical_columns])
        return encoder