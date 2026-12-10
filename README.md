# Predikce studijní úspěšnosti vysokoškolských studentů

## 1. Základní informace

- Autor: Jan Dvořák
- Škola: ČVUT v Praze – Fakulta strojní
- Předmět: Objektově orientované programování (OOP)
- Akademický rok: 2026/2027
- Programovací jazyk: Python 3.12.4

## 2. Popis a cíl projektu

Cílem projektu je vytvořit aplikaci pro predikci studijní
úspěšnosti vysokoškolských studentů pomocí metod strojového
učení a s využitím principů objektově orientovaného
programování.

Aplikace umožňuje načítání, analýzu a předzpracování dat,
trénování klasifikačních modelů, jejich vyhodnocování,
optimalizaci hyperparametrů a predikci výsledku studia.

## 3. Dataset

Projekt využívá veřejně dostupný dataset
Predict Students' Dropout and Academic Success
z UCI Machine Learning Repository.

Zdroj:
https://archive.ics.uci.edu/dataset/697/predict+students+dropout+and+academic+success

Dataset obsahuje:

- 4424 záznamů studentů
- 36 vstupních atributů
- 1 cílovou proměnnou (Target)
- 3 cílové třídy

Cílové třídy:

- Dropout – student ukončil studium bez absolvování
- Enrolled – student stále studuje
- Graduate – student úspěšně absolvoval studium

## 4. Funkcionality aplikace

Program obsahuje interaktivní uživatelské menu:

1. Průzkumová analýza dat (EDA)
2. Trénování a vyhodnocení modelů
3. Křížová validace
4. Automatické ladění hyperparametrů
5. Ruční nastavení hyperparametrů
6. Křivky učení
7. Kompletní analýza
8. Predikce vlastního studenta
9. Spuštění jednotkových testů
0. Ukončení programu

Pro klasifikaci jsou použity následující modely:

- Rozhodovací strom (Decision Tree)
- Logistická regrese (Logistic Regression)
- Referenční model (Baseline)

Modely jsou vyhodnocovány pomocí metrik Accuracy,
Precision, Recall, F1-score a AUC.

Součástí aplikace jsou také matice záměn, ROC křivky,
křivky učení a grafické porovnání modelů.

## 5. Struktura projektu

| Soubor / adresář | Popis |
|---|---|
| main.py | Hlavní program a uživatelské menu |
| data_loader.py | Načítání datasetu |
| data_analyzer.py | Průzkumová analýza dat |
| data_preprocessor.py | Předzpracování a rozdělení dat |
| base_model.py | Abstraktní základní třída modelů |
| decision_tree_model.py | Implementace rozhodovacího stromu |
| logistic_regression_model.py | Implementace logistické regrese |
| baseline_model.py | Implementace referenčního modelu |
| model_evaluator.py | Výpočet hodnoticích metrik |
| model_validator.py | Křížová validace a křivky učení |
| result_visualizer.py | Grafická vizualizace výsledků |
| data/ | Vstupní dataset |
| tests/ | Automatizované testy |
| requirements.txt | Seznam potřebných knihoven |
| README.md | Dokumentace projektu |

## 6. Principy objektově orientovaného programování

### Abstrakce

Abstraktní třída BaseModel definuje společné rozhraní
pro všechny klasifikační modely.

### Dědičnost

Třídy DecisionTreeModel, LogisticRegressionModel
a BaselineModel dědí ze základní třídy BaseModel.

### Polymorfismus

Jednotlivé modely implementují stejné rozhraní,
díky kterému je možné je jednotným způsobem trénovat,
vyhodnocovat a validovat.

### Zapouzdření

Vnitřní implementace modelů a nástrojů pro předzpracování
dat je oddělena od ostatních částí programu.
Přístup k jejich funkcionalitám je zajištěn pomocí
veřejných metod.

## 7. Instalace

Projekt byl vyvíjen a testován v prostředí Python 3.12.4.

Po stažení repozitáře otevřete terminál v hlavním
adresáři projektu a nainstalujte potřebné knihovny:

```bash
python -m pip install -r requirements.txt
```

## 8. Spuštění programu

V hlavním adresáři projektu spusťte:

```bash
python main.py
```

Po spuštění se zobrazí hlavní uživatelské menu.

Grafická okna je nutné zavřít, aby program mohl
pokračovat v zobrazování menu.

## 9. Automatizované testování

Projekt obsahuje 18 automatizovaných testů
implementovaných pomocí knihovny unittest.

Testy ověřují:

- Načítání datasetu
- Předzpracování dat
- Abstraktní základní třídu
- Trénování a predikci modelů
- Predikované pravděpodobnosti
- Cílové třídy
- Hodnoticí metriky
- Křížovou validaci
- Křivky učení

Testy lze spustit přímo z hlavního menu aplikace
(volba 9) nebo pomocí příkazu:

```bash
python -m unittest discover -s tests -v
```

## 10. Výsledky

Při pětinásobné křížové validaci byly dosaženy
následující průměrné hodnoty F1-score (macro):

| Model | F1-score |
|---|---:|
| Baseline | 22,20 % |
| Rozhodovací strom | 62,05 % |
| Optimalizovaný rozhodovací strom | 66,24 % |
| Logistická regrese | 70,13 % |
| Optimalizovaná logistická regrese | 70,13 % |

Nejlepších validačních výsledků dosáhla logistická
regrese, jejíž přesnost (Accuracy) na testovací
množině dosáhla 77,06 %.

Predikce vlastního studenta slouží pouze k demonstraci
funkcionality modelu. Část vstupních atributů je převzata
ze šablony a model využívá výsledky obou semestrů.
Predikce proto nepředstavuje spolehlivý odhad úspěšnosti
konkrétního studenta na jiné vysoké škole.

## 11. Využití generativní umělé inteligence

Při vývoji projektu byl využíván nástroj ChatGPT
pro konzultace teorie, návrh a kontrolu částí kódu,
řešení chyb a přípravu dokumentace.