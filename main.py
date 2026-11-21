# Import vlastních tříd
from data_loader import DataLoader
from data_preprocessor import DataPreprocessor

import pandas as pd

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

    
# === 3. ONE-HOT ENCODING ===
    
    # Naučení encoderu na trénovacích datech
    encoder = preprocessor.fit_encoder(X_train)                  
    
    # Převod kategoriálních proměnných podle seznamu uloženého v objektu
    X_train_encoded = encoder.transform(X_train[preprocessor.categorical_columns])
    X_test_encoded = encoder.transform(X_test[preprocessor.categorical_columns])

# === 4. PŘÍPRAVA ZBÝVAJÍCÍCH PROMĚNNÝCH ===

    remaining_columns = X_train.columns.drop(preprocessor.categorical_columns)

    print("Počet zbývajících sloupců:", len(remaining_columns))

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

    #print("\nSeznam vstupních proměnných:")
    #for sloupec in X_train.columns:
    #    print(sloupec)

    #print("\nHodnoty rodinného stavu:")
    #print(X_train["Marital status"].value_counts().sort_index())

    #print("\nOne-Hot Encoding rodinného stavu:")
    #print(pd.get_dummies(X_train["Marital status"], dtype=int).head())

    #print("Naučené kategorie:", encoder.categories_)
    #print("\nZakódované údaje prvních pěti studentů:")
    #print(X_train_encoded[:5].toarray())
    print("Rozměry zakódovaných trénovacích dat:", X_train_encoded.shape)
    print("Rozměry zakódovaných testovacích dat:", X_test_encoded.shape)

    # Výpis všech vstupních proměnných s jejich pořadím
    for i, column in enumerate(X_train.columns, start=1):
        print(f"{i}. {column}")

# Spuštění hlavní funkce při přímém spuštění souboru
if __name__ == "__main__":
    main()
