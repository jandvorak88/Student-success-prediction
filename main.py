# Import vlastních tříd
from data_loader import DataLoader
from data_preprocessor import DataPreprocessor

import pandas as pd

def main():
    loader = DataLoader("data/data.csv")            # Načtení datasetu studentů
    studenti = loader.load_data()

    preprocessor = DataPreprocessor("Target")                # Vytvoření objektu pro předzpracování dat
    X, y = preprocessor.split_features_target(studenti)         # Oddělení vstupních údajů X a výsledků studia y
    X_train, X_test, y_train, y_test = preprocessor.split_train_test(X, y)      # Rozdělení dat na trénovací a testovací množinu

    encoder = preprocessor.fit_encoder(X_train)                 # Naučení encoderu na kategoriích z trénovacích dat
    print("Naučené kategorie:", encoder.categories_)

# Kontrolní výpisy pro ověření správného zpracování dat

    #print("Počet studentů:", len(studenti))
    #print("Počet sloupců:", len(studenti.columns))
    #print(studenti.head())
    
    #print("\nRozložení studentů podle výsledku:")
    #print(studenti["Target"].value_counts())

    #print("\nPočet chybějících hodnot:")
    #print(studenti.isnull().sum().sum())

    print("Trénovací data:", X_train.shape)
    print("Testovací data:", X_test.shape)

    print("\nTrénovací množina:")
    print(y_train.value_counts(normalize=True))

    print("\nTestovací množina:")
    print(y_test.value_counts(normalize=True))

    print("\nRozměry vstupních dat:", X.shape)
    print("Rozměry cílové proměnné:", y.shape)

    print("\nDatové typy vstupních proměnných:")
    print(X_train.dtypes.value_counts())

    print("\nSeznam vstupních proměnných:")
    for sloupec in X_train.columns:
        print(sloupec)

    print("\nHodnoty rodinného stavu:")
    print(X_train["Marital status"].value_counts().sort_index())

    print("\nOne-Hot Encoding rodinného stavu:")
    print(pd.get_dummies(X_train["Marital status"], dtype=int).head())

# Spuštění hlavní funkce při přímém spuštění souboru
if __name__ == "__main__":
    main()
