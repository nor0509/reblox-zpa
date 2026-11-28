Moduł inżynierii danych realizujący pobieranie danych z API SteamSpy oraz Steam Storefront, zapis punktów kontrolnych w bazie SQLite oraz eksport wynikowych zbiorów danych do formatu Apache Parquet pod eksploracyjną analizę danych (EDA).

## Uruchomienie

```bash
cp .env.example .env
# Uruchomienie pełnego cyklu (Discover -> Filter -> Enrich -> Export) w tle:
docker compose up --build -d

# Podgląd logów:
docker compose logs -f

# Sprawdzenie statusu kolejki w bazie SQLite:
docker compose run --rm ingestion-worker status
```

```python

import pandas as pd

df_games = pd.read_parquet("data/processed/games.parquet")
df_tags = pd.read_parquet("data/processed/tags.parquet")

############################################################
import polars as pl

df_games = pl.read_parquet("data/processed/games.parquet")
df_tags = pl.read_parquet("data/processed/tags.parquet")
```

## Modele i analiza nisz

```bash
# Przygotuj cechy train/test z warstwy Silver:
python -m src.cli preprocess

# Uruchom clustering, analizę anomalii, modele i raporty:
python -m src.cli model --tuning-trials 20
```

Optuna wykonuje osobne wyszukiwanie hiperparametrów LightGBM dla klasyfikacji i
regresji. Wybór odbywa się przez 5-fold CV na zbiorze treningowym; wynik CV może być
optymistyczny po przeszukaniu wielu konfiguracji, dlatego test jest używany wyłącznie
do końcowej oceny. Opcja `--tuning-trials` ustawia liczbę prób dla każdego modelu,
a wyniki wszystkich prób wraz z parametrami trafiają do `model_summary.csv`.

Wyniki są zapisywane w `reports/modeling/`. Do analizy służy notebook
`notebooks/modeling_results.ipynb`; pipeline zapisuje trzy czytelne pliki:

- `model_summary.csv` — metryki modeli, podsumowania walidacji krzyżowej, profile hipotez i 10 najważniejszych cech SHAP dla modeli LightGBM,
- `cluster_profiles.csv` — liczebność, dominujące gatunki/kategorie i wskaźniki klastrów,
- `anomaly_games.csv` — wykryte anomalie z nazwami gier i cechami do sprawdzenia.

Klasyfikacja oznacza względny hit jako grę z najwyższych 10% tempa recenzji w trzyletniej kohorcie premier. Regresja przewiduje średnie tempo przybywania właścicieli SteamSpy na dzień. Scenariusze przychodu w profilu cenowym są orientacyjne i nie oznaczają rzeczywistej sprzedaży ani zysku.