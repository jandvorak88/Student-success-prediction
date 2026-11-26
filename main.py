# Import externích knihoven
import pandas as pd
from scipy.sparse import hstack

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

    
# === 3. KÓDOVÁNÍ KATEGORIÁLNÍCH PROMĚNNÝCH (ONE-HOT ENCODING) ===
    # Naučení encoderu na trénovacích datech
    encoder = preprocessor.fit_encoder(X_train)                  
    
    # Převod kategoriálních proměnných podle seznamu uloženého v objektu
    X_train_encoded = encoder.transform(X_train[preprocessor.categorical_columns])
    X_test_encoded = encoder.transform(X_test[preprocessor.categorical_columns])

# === 4. STANDARDIZACE ČÍSELNÝCH PROMĚNNÝCH ===
    # Příprava standardizace na trénovacích datech
    scaler = preprocessor.fit_scaler(X_train)

    # Standardizace číselných proměnných
    X_train_scaled = scaler.transform(X_train[preprocessor.numerical_columns])
    X_test_scaled = scaler.transform(X_test[preprocessor.numerical_columns])

# === 5. PŘÍPRAVA BINÁRNÍCH PROMĚNNÝCH ===
    # Vyloučení kategoriálních a číselných sloupců
    binary_columns = X_train.columns.drop(
        preprocessor.categorical_columns + preprocessor.numerical_columns)

    # Výběr binárních proměnných
    X_train_binary = X_train[binary_columns]
    X_test_binary = X_test[binary_columns]

# === 6. SPOJENÍ VSTUPNÍCH DAT ===
    # Spojení zakódovaných, standardizovaných a binárních proměnných
    X_train_final = hstack([
        X_train_encoded, 
        X_train_scaled, 
        X_train_binary
        ])
    X_test_final = hstack([
        X_test_encoded, 
        X_test_scaled, 
        X_test_binary
        ])    

# === 7. KONTROLNÍ VÝPISY ===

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
    # print("Rozměry zakódovaných trénovacích dat:", X_train_encoded.shape)
    # print("Rozměry zakódovaných testovacích dat:", X_test_encoded.shape)

    # Výpis všech vstupních proměnných s jejich pořadím
    # for i, column in enumerate(X_train.columns, start=1):
    #     print(f"{i}. {column}")

    # print("Počet zbývajících sloupců:", len(remaining_columns))
    # print("Zbývající trénovací data:", X_train_remaining.shape)
    # print("Zbývající testovací data:", X_test_remaining.shape)

    # Výpis kategoriálních proměnných určených pro One-Hot Encoding
    for i, column in enumerate(preprocessor.categorical_columns, start=1):
        print(f"{i}.{column}")

    print("Finální trénovací data:", X_train_final.shape)
    print("Finální testovací data:", X_test_final.shape)

    print("Standardizovaná trénovací data:", X_train_scaled.shape)
    print("Standardizovaná testovací data:", X_test_scaled.shape)

    print("Binární proměnné:", len(binary_columns))

    # Kontrola hodnot binárních proměnných
    print(X_train_binary.isin([0, 1]).all())
    print(X_test_binary.isin([0, 1]).all())

    # Kontrola standardizace trénovacích dat
    print(X_train_scaled.mean(axis=0).round(6))
    print(X_train_scaled.std(axis=0).round(6))

    # Porovnání hodnoty před standardizací a po ní
    print("Původní věk:", X_train["Age at enrollment"].iloc[0])
    print("Standardizovaný věk:", X_train_scaled[0, 3])

# Spuštění hlavní funkce při přímém spuštění souboru
if __name__ == "__main__":
    main()
