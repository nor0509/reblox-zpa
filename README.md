# reblox-zpa
Repozytorium utworzone na potrzeby projektu zespołowego. UEKAT

## Modelowanie

```bash
python -m src.cli preprocess
python -m src.cli model --tuning-trials 20
```

Optuna optymalizuje LightGBM osobno dla klasyfikacji (AUC) i regresji (RMSE w skali
logarytmicznej), używając 5-fold CV wyłącznie na części treningowej. Zbiór testowy
pozostaje odłożony do końcowej oceny; wynik CV służy do wyboru parametrów i może być
optymistyczny po przeszukaniu wielu konfiguracji. Każda próba oraz jej parametry i
wyniki CV są zapisywane w `reports/modeling/model_summary.csv`; notebook wynikowy
znajduje się w `notebooks/modeling_results.ipynb`.
