# Import externích knihoven
#Import pandas as pd

# Import vlastních tříd
from data_loader import DataLoader
from data_preprocessor import DataPreprocessor
from decision_tree_model import DecisionTreeModel
from logistic_regression_model import LogisticRegressionModel
from model_evaluator import ModelEvaluator
from result_visualizer import ResultVisualizer
from baseline_model import BaselineModel
from data_analyzer import DataAnalyzer
from model_validator import ModelValidator


def run_complete_analysis():
# === 1. NAČTENÍ DAT ===
    loader = DataLoader("data/data.csv")
    studenti = loader.load_data()

# === 2. PRŮZKUMOVÁ ANALÝZA DAT ===
    analyzer = DataAnalyzer(studenti)

    analyzer.summarize()
    analyzer.descriptive_statistics()
    analyzer.plot_target_distribution()
    analyzer.plot_numerical_distributions()
    analyzer.plot_correlation_matrix()
    analyzer.plot_outliers()
    analyzer.plot_target_comparison()
    
# === 3. PŘÍPRAVA DAT ===
    # Vytvoření objektu pro předzpracování dat
    preprocessor = DataPreprocessor("Target")

    # Oddělení vstupních údajů X a výsledků studia y
    X, y = preprocessor.split_features_target(studenti)

    # Rozdělení dat na trénovací a testovací množinu
    X_train, X_test, y_train, y_test = preprocessor.split_train_test(X, y)

    # Křížová validace
    validator = ModelValidator()

    model_classes = [
        DecisionTreeModel,
        LogisticRegressionModel,
        BaselineModel
    ]

    for model_class in model_classes:
        score = validator.cross_validate(
            model_class, X_train, y_train)

        print(f"{model_class.__name__} - CV F1-score: {score:.2%}")

    # Ladění hyperparametrů rozhodovacího stromu
    print("\n=== LADĚNÍ ROZHODOVACÍHO STROMU ===")

    depths = [3, 5, 10, 15, 20]
    leaf_sizes = [1, 5, 10]

    best_score = -1
    best_params = {}

    for depth in depths:
        for leaf_size in leaf_sizes:
            score = validator.cross_validate(
                DecisionTreeModel,
                X_train,
                y_train,
                max_depth=depth,
                min_samples_leaf=leaf_size
            )

            print(f"Depth: {depth}, Leaf: {leaf_size}, F1: {score:.2%}")

            if score > best_score:
                best_score = score
                best_params = {
                    "max_depth": depth,
                    "min_samples_leaf": leaf_size
                }

    print("\nNejlepší hyperparametry:", best_params)
    print(f"Nejlepší CV F1-score: {best_score:.2%}")

    # Ladění hyperparametrů logistické regrese
    print("\n=== LADĚNÍ LOGISTICKÉ REGRESE ===")

    c_values = [0.01, 0.1, 1.0, 10.0, 100.0]

    best_logistic_score = -1
    best_logistic_params = {}

    for c in c_values:
        score = validator.cross_validate(
            LogisticRegressionModel,
            X_train,
            y_train,
            C=c
        )

        print(f"C: {c}, F1-score: {score:.2%}")

        if score > best_logistic_score:
            best_logistic_score = score
            best_logistic_params = {"C": c}

    print("\nNejlepší hyperparametry:", best_logistic_params)
    print(f"Nejlepší CV F1-score: {best_logistic_score:.2%}")

# === 4. PŘÍPRAVA NÁSTROJŮ PRO PŘEDZPRACOVÁNÍ ===
    # Naučení encoderu a scaleru na trénovacích datech
    preprocessor.fit(X_train)

# === 5. TRANSFORMACE VSTUPNÍCH DAT ===
    # Předzpracování dat podle naučených parametrů
    X_train_final = preprocessor.transform(X_train)
    X_test_final = preprocessor.transform(X_test)

# === 6. TRÉNOVÁNÍ MODELU ===
    # Vytvoření seznamu modelů strojového učení
    models = [
        ("Decision Tree", DecisionTreeModel()),
        ("Decision Tree - tuned", DecisionTreeModel(**best_params)),
        ("Logistic Regression", LogisticRegressionModel()),
        ("Logistic Regression - tuned", LogisticRegressionModel(**best_logistic_params)),
        ("Baseline", BaselineModel())
    ]

    # Vytvoření objektu pro vyhodnocování modelů
    evaluator = ModelEvaluator()
    visualizer = ResultVisualizer()

    # Slovník pro uložení výsledků jednotlivých modelů
    results = {}


    # Postupné trénování a vyhodnocení jednotlivých modelů
    for model_name, model in models:
        print(f"\nModel: {model_name}")

        # Trénování modelu a predikce výsledků
        model.train(X_train_final, y_train)
        predictions = model.predict(X_test_final)

        # Predikce pravděpodobností a získání pořadí tříd
        probabilities = model.predict_proba(X_test_final)
        classes = model.get_classes()

        # Výpočet hodnoticích metrik
        accuracy = evaluator.calculate_accuracy(y_test, predictions)
        precision = evaluator.calculate_precision(y_test, predictions)
        recall = evaluator.calculate_recall(y_test, predictions)
        f1 = evaluator.calculate_f1(y_test, predictions)
        matrix = evaluator.calculate_confusion_matrix(y_test, predictions)
        auc = evaluator.calculate_auc(y_test, probabilities, classes)

        # Uložení hodnoticích metrik do slovníku
        results[model_name] = {
            "Accuracy": accuracy,
            "Precision": precision,
            "Recall": recall,
            "F1-score": f1,
            "AUC": auc
        }

        # Výpis hodnoticích metrik
        print(f"Accuracy: {accuracy:.2%}")
        print(f"Precision: {precision:.2%}")
        print(f"Recall: {recall:.2%}")
        print(f"F1-score: {f1:.2%}")
        print(f"AUC: {auc:.2%}")

        # Výpis matice záměn
        print("\nMatice záměn:")
        print(matrix)

        # Grafické zobrazení matice záměn
        visualizer.plot_confusion_matrix(
            matrix, model_name
        )
        # Grafické zobrazení ROC křivek
        visualizer.plot_roc_curves(
            y_test,
            probabilities,
            classes,
            model_name
        )

    visualizer.plot_metrics_comparison(results)
# === 7. KŘIVKY UČENÍ ===

    learning_models = [
        ("Decision Tree - tuned", DecisionTreeModel, best_params),
        ("Logistic Regression - tuned", LogisticRegressionModel,
         best_logistic_params)
    ]

    for model_name, model_class, params in learning_models:

        # Výpočet křivek učení
        sizes, train_scores, val_scores = validator.calculate_learning_curve(
            model_class, X_train, y_train, **params
        )

        # Grafické zobrazení křivek učení
        visualizer.plot_learning_curve(
            sizes, train_scores, val_scores, model_name
        )

# === 8. ZOBRAZENÍ VŠECH GRAFŮ ===
    visualizer.show()



# === 9. KONTROLNÍ VÝPISY ===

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

    # print("Finální trénovací data:", X_train_final.shape)
    # print("Finální testovací data:", X_test_final.shape)

    # # Výpis prvních deseti předpovězených výsledků
    # print("Predikce:", predictions[:10])

    # # Výpis prvních deseti skutečných výsledků
    # print("Skutečnost:", y_test.iloc[:10].to_numpy())

    # # Výpočet celkové úspěšnosti modelu
    # accuracy = accuracy_score(y_test, predictions)

    # # Výpis úspěšnosti v procentech
    # print(f"Úspěšnost modelu: {accuracy:.2%}")

# === 10. SAMOSTATNÁ PRŮZKUMOVÁ ANALÝZA DAT ===
def run_eda():
    # Kód průzkumové analýzy

    loader = DataLoader("data/data.csv")
    studenti = loader.load_data()

    analyzer = DataAnalyzer(studenti)
    visualizer = ResultVisualizer()

    # Podmenu průzkumové analýzy dat
    while True:
        print("\n=== PRŮZKUMOVÁ ANALÝZA DAT ===")
        print("1. Základní informace o datasetu")
        print("2. Popisná statistika")
        print("3. Rozložení cílových tříd")
        print("4. Rozložení číselných atributů")
        print("5. Korelační matice")
        print("6. Analýza odlehlých hodnot")
        print("7. Porovnání cílových tříd")
        print("8. Zobrazit kompletní EDA")
        print("0. Návrat do hlavního menu")

        choice = input("Zadejte svou volbu: ")

        if choice == "1":
            analyzer.summarize()

        elif choice == "2":
            analyzer.descriptive_statistics()

        elif choice == "3":
            analyzer.plot_target_distribution()
            visualizer.show()

        elif choice == "4":
            analyzer.plot_numerical_distributions()
            visualizer.show()

        elif choice == "5":
            analyzer.plot_correlation_matrix()
            visualizer.show()

        elif choice == "6":
            analyzer.plot_outliers()
            visualizer.show()

        elif choice == "7":
            analyzer.plot_target_comparison()
            visualizer.show()

        elif choice == "8":
            analyzer.summarize()
            analyzer.descriptive_statistics()
            analyzer.plot_target_distribution()
            analyzer.plot_numerical_distributions()
            analyzer.plot_correlation_matrix()
            analyzer.plot_outliers()
            analyzer.plot_target_comparison()
            visualizer.show()

        elif choice == "0":
            break

        else:
            print("Neplatná volba, zkuste to znovu.")

# === 11. PŘÍPRAVA TRÉNOVACÍCH A TESTOVACÍCH DAT ===
def prepare_data():

    # Načtení datasetu
    loader = DataLoader("data/data.csv")
    studenti = loader.load_data()

    # Rozdělení vstupních atributů a cílové proměnné
    preprocessor = DataPreprocessor("Target")
    X, y = preprocessor.split_features_target(studenti)

    # Rozdělení na trénovací a testovací data
    X_train, X_test, y_train, y_test = preprocessor.split_train_test(X, y)

    return X_train, X_test, y_train, y_test

# === 12. TRÉNOVÁNÍ A VYHODNOCENÍ MODELŮ ===
def evaluate_models(models):

    # Načtení a rozdělení dat
    X_train, X_test, y_train, y_test = prepare_data()

    # Předzpracování dat
    preprocessor = DataPreprocessor("Target")
    preprocessor.fit(X_train)

    X_train_final = preprocessor.transform(X_train)
    X_test_final = preprocessor.transform(X_test)

    # Inicializace nástrojů pro vyhodnocení
    evaluator = ModelEvaluator()
    visualizer = ResultVisualizer()

    results = {}

    # Trénování a vyhodnocení jednotlivých modelů
    for model_name, model in models:

        print(f"\n=== {model_name} ===")

        model.train(X_train_final, y_train)

        predictions = model.predict(X_test_final)
        probabilities = model.predict_proba(X_test_final)
        classes = model.get_classes()

        # Výpočet hodnoticích metrik
        accuracy = evaluator.calculate_accuracy(y_test, predictions)
        precision = evaluator.calculate_precision(y_test, predictions)
        recall = evaluator.calculate_recall(y_test, predictions)
        f1 = evaluator.calculate_f1(y_test, predictions)
        auc = evaluator.calculate_auc(y_test, probabilities, classes)

        matrix = evaluator.calculate_confusion_matrix(y_test, predictions)

        # Uložení výsledků
        results[model_name] = {
            "Accuracy": accuracy,
            "Precision": precision,
            "Recall": recall,
            "F1-score": f1,
            "AUC": auc
        }

        # Výpis výsledků
        print(f"Accuracy: {accuracy:.2%}")
        print(f"Precision: {precision:.2%}")
        print(f"Recall: {recall:.2%}")
        print(f"F1-score: {f1:.2%}")
        print(f"AUC: {auc:.2%}")

        print("\nMatice záměn:")
        print(matrix)

        # Vykreslení grafů
        visualizer.plot_confusion_matrix(matrix, model_name)
        visualizer.plot_roc_curves(
            y_test, probabilities, classes, model_name
        )

    # Souhrn hodnoticích metrik
    visualizer.plot_metrics_comparison(results)

    # Zobrazení grafů
    visualizer.show()

# === 13. MENU TRÉNOVÁNÍ A VYHODNOCENÍ MODELŮ ===
def run_model_evaluation():

    while True:
        print("\n=== TRÉNOVÁNÍ A VYHODNOCENÍ MODELŮ ===")
        print("1. Rozhodovací strom")
        print("2. Logistická regrese")
        print("3. Baseline model")
        print("4. Porovnání všech modelů")
        print("0. Návrat do hlavního menu")

        choice = input("Zadejte svou volbu: ")

        if choice == "1":
            evaluate_models([
                ("Decision Tree", DecisionTreeModel())
            ])

        elif choice == "2":
            evaluate_models([
                ("Logistic Regression", LogisticRegressionModel())
            ])

        elif choice == "3":
            evaluate_models([
                ("Baseline", BaselineModel())
            ])

        elif choice == "4":
            evaluate_models([
                ("Decision Tree", DecisionTreeModel()),
                ("Logistic Regression", LogisticRegressionModel()),
                ("Baseline", BaselineModel())
            ])

        elif choice == "0":
            break

        else:
            print("Neplatná volba, zkuste to znovu.")

# === 14. KŘÍŽOVÁ VALIDACE ===
def run_cross_validation():

    # Příprava dat
    X_train, X_test, y_train, y_test = prepare_data()

    # Inicializace validátoru
    validator = ModelValidator()

    # Seznam tříd modelů
    model_classes = [
        DecisionTreeModel,
        LogisticRegressionModel,
        BaselineModel
    ]

    print("\n=== KŘÍŽOVÁ VALIDACE ===")

    # Křížová validace jednotlivých modelů
    for model_class in model_classes:

        score = validator.cross_validate(
            model_class, X_train, y_train
        )

        print(f"{model_class.__name__} - CV F1-score: {score:.2%}")

# === 15. AUTOMATICKÉ LADĚNÍ HYPERPARAMETRŮ ===
def tune_models(X_train, y_train):

    validator = ModelValidator()

    # Ladění rozhodovacího stromu
    print("\n=== LADĚNÍ ROZHODOVACÍHO STROMU ===")

    depths = [3, 5, 10, 15, 20]
    leaf_sizes = [1, 5, 10]

    best_score = -1
    best_params = {}

    for depth in depths:
        for leaf_size in leaf_sizes:

            score = validator.cross_validate(
                DecisionTreeModel,
                X_train,
                y_train,
                max_depth=depth,
                min_samples_leaf=leaf_size
            )

            print(f"Depth: {depth}, Leaf: {leaf_size}, F1: {score:.2%}")

            if score > best_score:
                best_score = score
                best_params = {
                    "max_depth": depth,
                    "min_samples_leaf": leaf_size
                }

    print("\nNejlepší hyperparametry:", best_params)
    print(f"Nejlepší CV F1-score: {best_score:.2%}")

    # Ladění logistické regrese
    print("\n=== LADĚNÍ LOGISTICKÉ REGRESE ===")

    c_values = [0.01, 0.1, 1.0, 10.0, 100.0]

    best_logistic_score = -1
    best_logistic_params = {}

    for c in c_values:

        score = validator.cross_validate(
            LogisticRegressionModel,
            X_train,
            y_train,
            C=c
        )

        print(f"C: {c}, F1-score: {score:.2%}")

        if score > best_logistic_score:
            best_logistic_score = score
            best_logistic_params = {"C": c}

    print("\nNejlepší hyperparametry:", best_logistic_params)
    print(f"Nejlepší CV F1-score: {best_logistic_score:.2%}")

    return best_params, best_logistic_params

def run_hyperparameter_tuning():

    X_train, X_test, y_train, y_test = prepare_data()

    return tune_models(X_train, y_train)

# === 16. RUČNÍ NASTAVENÍ HYPERPARAMETRŮ ===
def run_manual_tuning():

    X_train, _, y_train, _ = prepare_data()

    validator = ModelValidator()

    while True:
        print("\n=== RUČNÍ NASTAVENÍ HYPERPARAMETRŮ ===")
        print("1. Rozhodovací strom")
        print("2. Logistická regrese")
        print("0. Návrat do hlavního menu")

        choice = input("\nZadejte svou volbu: ")

        if choice == "1":

            try:
                depth = int(input("\nZadejte max_depth: "))
                leaf_size = int(input("Zadejte min_samples_leaf: "))

                if depth < 1 or leaf_size < 1:
                    print("Hodnoty musí být kladné.")
                    continue

                score = validator.cross_validate(
                    DecisionTreeModel,
                    X_train,
                    y_train,
                    max_depth=depth,
                    min_samples_leaf=leaf_size
                )

                print(f"\nCV F1-score: {score:.2%}")

            except ValueError:
                print("Zadejte platné celé číslo.")

        elif choice == "2":

            try:
                c = float(input("\nZadejte hodnotu C: "))

                if not 0 < c < float("inf"):
                    print("Hodnota C musí být kladná a konečná.")
                    continue

                score = validator.cross_validate(
                    LogisticRegressionModel,
                    X_train,
                    y_train,
                    C=c
                )

                print(f"CV F1-score: {score:.2%}")

            except ValueError:
                print("Zadejte platné číslo.")

        elif choice == "0":
            break

        else:
            print("Neplatná volba, zkuste to znovu.")

# === 17. KŘIVKY UČENÍ ===
def run_learning_curves():

    X_train, _, y_train, _ = prepare_data()

    validator = ModelValidator()
    visualizer = ResultVisualizer()

    # Nejlepší dosud nalezené hyperparametry
    learning_models = [
        ("Decision Tree", DecisionTreeModel,
         {"max_depth": 10, "min_samples_leaf": 10}),

        ("Logistic Regression", LogisticRegressionModel,
         {"C": 1.0})
    ]

    # Výpočet křivek učení
    for model_name, model_class, params in learning_models:

        print(f"\nVýpočet křivky učení: {model_name}")

        sizes, train_scores, val_scores = validator.calculate_learning_curve(
            model_class, X_train, y_train, **params
        )

        visualizer.plot_learning_curve(
            sizes, train_scores, val_scores, model_name
        )

    visualizer.show()

# === 18. PREDIKCE VLASTNÍHO STUDENTA ===
def run_student_prediction():

    # Příprava trénovacích dat
    X_train, _, y_train, _ = prepare_data()

    # Předzpracování dat
    preprocessor = DataPreprocessor("Target")
    preprocessor.fit(X_train)

    X_train_final = preprocessor.transform(X_train)

    # Trénování nejlepšího modelu
    model = LogisticRegressionModel(C=1.0)
    model.train(X_train_final, y_train)

    # Vytvoření výchozího studenta
    student = X_train.sample(n=1, random_state=42).copy()

    print("\n=== PREDIKCE VLASTNÍHO STUDENTA ===")
    print("Stisknutím Enteru ponecháte výchozí hodnotu.")

    index = student.index[0]

    # Pomocná funkce pro zadávání celých čísel
    def read_value(label, default, minimum, maximum):

        while True:
            try:
                value = input(f"{label} [{default}]: ")

                if value == "":
                    value = default
                else:
                    value = int(value)

                if minimum <= value <= maximum:
                    return value

                print(f"Zadejte hodnotu od {minimum} do {maximum}.")

            except ValueError:
                print("Zadejte platné celé číslo.")

    # Zadání věku
    student.at[index, "Age at enrollment"] = read_value(
        "Věk při nástupu",
        int(student.at[index, "Age at enrollment"]),
        17, 70
    )

    # Zadání studijních výsledků
    for semester in ["1st", "2nd"]:

        prefix = f"Curricular units {semester} sem"

        print(f"\n=== {semester} SEMESTR ===")

        old_enrolled = int(student.at[index, f"{prefix} (enrolled)"])
        old_approved = int(student.at[index, f"{prefix} (approved)"])

        enrolled = read_value(
            "Počet zapsaných předmětů",
            old_enrolled,
            0, int(X_train[f"{prefix} (enrolled)"].max())
        )

        approved = read_value(
            "Počet splněných předmětů",
            min(old_approved, enrolled),
            0, enrolled
        )

        student.at[index, f"{prefix} (enrolled)"] = enrolled
        student.at[index, f"{prefix} (approved)"] = approved

        # Úprava souvisejících atributů při změně údajů
        if enrolled != old_enrolled or approved != old_approved:

            student.at[index, f"{prefix} (credited)"] = 0
            student.at[index, f"{prefix} (evaluations)"] = enrolled
            student.at[index, f"{prefix} (without evaluations)"] = 0

            if approved == 0:
                student.at[index, f"{prefix} (grade)"] = 0

            elif student.at[index, f"{prefix} (grade)"] == 0:
                student.at[index, f"{prefix} (grade)"] = 12.0

    # Předzpracování vlastního studenta
    student_final = preprocessor.transform(student)

    # Predikce výsledku studia
    prediction = model.predict(student_final)
    probabilities = model.predict_proba(student_final)
    classes = model.get_classes()

    # Výpis výsledků
    print("\n=== VÝSLEDEK PREDIKCE ===")
    print(f"Predikce: {prediction[0]}\n")

    for class_name, probability in zip(classes, probabilities[0]):
        print(f"{class_name}: {probability:.2%}")

    print("\nPouze demonstrační predikce.")
    print("Ostatní údaje vycházejí ze šablony a předpokladů.")

# === 19. HLAVNÍ MENU PROGRAMU ===
def main():

    while True:
        print("\n=== PREDIKCE STUDIJNÍ ÚSPĚŠNOSTI ===")
        print("1. Průzkumová analýza dat (EDA)")
        print("2. Trénování a vyhodnocení modelů")
        print("3. Křížová validace")
        print("4. Automatické ladění hyperparametrů")
        print("5. Ruční nastavení hyperparametrů")
        print("6. Křivky učení")
        print("7. Spustit kompletní analýzu")
        print("8. Predikce vlastního studenta")
        print("0. Ukončit program")

        choice = input("Zadejte svou volbu: ")

        if choice == "1":
            run_eda()

        elif choice == "2":
            run_model_evaluation()

        elif choice == "3":
            run_cross_validation()

        elif choice == "4":
            run_hyperparameter_tuning()

        elif choice == "5":
            run_manual_tuning()

        elif choice == "6":
            run_learning_curves()

        elif choice == "7":
            run_complete_analysis()

        elif choice == "8":
            run_student_prediction()

        elif choice == "0":
            print("Program ukončen.")
            break

        else:
            print("Neplatná volba, zkuste to znovu")

# Spuštění hlavní funkce 
if __name__ == "__main__":
    main()
