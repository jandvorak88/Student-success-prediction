# Import externích knihoven
import pandas as pd

# Import vlastních tříd
from data_loader import DataLoader
from data_preprocessor import DataPreprocessor

def main():
# === 1. NAČTENÍ DAT ===
    loader = DataLoader("data/data.csv")
    studenti = loader.load_data()

# === 2. PŘÍPRAVA DAT ===
    # Vytvoření objektu pro předzpracování dat
    preprocessor = DataPreprocessor("Target")

    # Oddělení vstupních údajů X a výsledků studia y
    X, y = preprocessor.split_features_target(studenti)

    # Rozdělení dat na trénovací a testovací množinu
    X_train, X_test, y_train, y_test = preprocessor.split_train_test(X, y)

# === 3. PŘÍPRAVA NÁSTROJŮ PRO PŘEDZPRACOVÁNÍ ===
    # Naučení encoderu a scaleru na trénovacích datech
    preprocessor.fit(X_train)

# === 4. TRANSFORMACE VSTUPNÍCH DAT ===
    # Předzpracování dat podle naučených parametrů
    X_train_final = preprocessor.transform(X_train)
    X_test_final = preprocessor.transform(X_test)

# === 5. KONTROLNÍ VÝPISY ===

    #print("Počet studentů:", len(studenti))
    #print("Počet sloupců:", len(studenti.columns))
    #print(studenti.head())

    #print("\nRozložení studentů podle výsledku:")
    #print(studenti["Target"].value_counts())

    #print("\nPočet chybějících hodnot:")
    #print(studenti.isnull().sum().sum())

    #print("Trénovací data:", X_train.shape)
    #print("Testovací data:", X_test.shape)

    #print("\nTrénovací množina:")
    #print(y_train.value_counts(normalize=True))

    #print("\nTestovací množina:")
    #print(y_test.value_counts(normalize=True))

    #print("\nRozměry vstupních dat:", X.shape)
    #print("Rozměry cílové proměnné:", y.shape)

    #print("\nDatové typy vstupních proměnných:")
    #print(X_train.dtypes.value_counts())

    #print("\nHodnoty rodinného stavu:")
    #print(X_train["Marital status"].value_counts().sort_index())

    #print("\nOne-Hot Encoding rodinného stavu:")
    #print(pd.get_dummies(X_train["Marital status"], dtype=int).head())

    # Výpis všech vstupních proměnných s jejich pořadím
    # for i, column in enumerate(X_train.columns, start=1):
    #     print(f"{i}. {column}")

    # Výpis kategoriálních proměnných určených pro One-Hot Encoding
    # for i, column in enumerate(preprocessor.categorical_columns, start=1):
    #     print(f"{i}.{column}")

    print("Finální trénovací data:", X_train_final.shape)
    print("Finální testovací data:", X_test_final.shape)

# Spuštění hlavní funkce při přímém spuštění souboru
if __name__ == "__main__":
    main()
