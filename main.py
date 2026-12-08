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


def main():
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


# Spuštění hlavní funkce při přímém spuštění souboru
if __name__ == "__main__":
    main()
