# Geospatial Terrorism Risk Mapping

This project uses open historical terrorism records from Our World in Data (sourced from the Global Terrorism Database, START / University of Maryland, 1970 - 2021) together with Natural Earth 110m country boundaries to map global attack hotspots and train a Random Forest model that estimates yearly country-level risk.

## How it works

- `risk_data.py` downloads and caches three public CSV datasets (`attacks.csv`, `method.csv`, `suicide.csv`) and `countries_110m.geojson` inside `data/`. It matches 165 countries by ISO-3 code, extracts each country's `(lon, lat)` centroid with Shapely, and builds strictly lagged features using only past years (`lag1_attacks`, `roll3_attacks`, `lag1_deaths`, `lag1_injuries`, `lag1_bombing`, `lag1_armed`, `lag1_suicide`, `lon`, `lat`) to predict whether the next year has high activity (`Attacks >= 10`).
- `run_model.py` splits the timeline chronologically (`<= 2016` for training, `2017 - 2021` for held-out testing), fits a scikit-learn `RandomForestClassifier`, compares it against a persistence baseline (`lag1_attacks >= 10`), prints test metrics, and exports predicted probabilities to `results/country_risk_scores.csv`.
- `plots.py` renders the world choropleth maps and evaluation plots in `figures/`.

## How to run

Install the required packages:
```bash
pip install -r requirements.txt
```

Run the pipeline and generate the maps:
```bash
python run_model.py
```

## Results

![Historical Hotspots Map](figures/1_historical_hotspots_map.png)

![Predicted Geospatial Risk Map](figures/2_predicted_risk_map.png)

![Model Evaluation](figures/3_model_evaluation.png)

On the held-out test window (`2017 - 2021`, 825 country-year rows across 165 matched countries after training on 6,557 rows from `<= 2016`), the Random Forest model achieved:
- Accuracy: `0.937` (vs `0.931` persistence baseline)
- Precision: `0.914` | Recall: `0.869` | F1: `0.891` (vs `0.885` persistence baseline)
- ROC-AUC: `0.980`

In the 2021 test year, the model flags ongoing high-activity hotspots (`P >= 0.96`) across countries such as Afghanistan, Iraq, Nigeria, Yemen, Pakistan, Syria, Somalia, Philippines, Colombia, and India, with prior-year attack count and 3-year rolling average carrying the largest feature importance.
