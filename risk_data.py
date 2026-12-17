import json
import os
import pandas as pd
import requests
from shapely.geometry import shape

DATA_URLS = {
    "attacks.csv": "https://ourworldindata.org/grapher/terrorist-attacks-fatalities-and-injuries.csv",
    "method.csv": "https://ourworldindata.org/grapher/deaths-from-terrorist-attacks-by-method.csv",
    "suicide.csv": "https://ourworldindata.org/grapher/suicide-and-other-terrorist-attacks.csv",
    "countries_110m.geojson": "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/ne_110m_admin_0_countries.geojson",
}

FEATURE_COLS = [
    "lag1_attacks",
    "roll3_attacks",
    "lag1_deaths",
    "lag1_injuries",
    "lag1_bombing",
    "lag1_armed",
    "lag1_suicide",
    "lon",
    "lat",
]


def ensure_data(data_dir="data"):
    os.makedirs(data_dir, exist_ok=True)
    for name in DATA_URLS:
        path = os.path.join(data_dir, name)
        if not os.path.exists(path):
            print(f"Downloading {name}...", flush=True)
            res = requests.get(DATA_URLS[name], timeout=30)
            res.raise_for_status()
            with open(path, "wb") as f:
                f.write(res.content)


def load_countries(data_dir="data"):
    path = os.path.join(data_dir, "countries_110m.geojson")
    with open(path, "r", encoding="utf-8") as f:
        geo = json.load(f)

    countries = {}
    for feat in geo["features"]:
        props = feat["properties"]
        iso = props.get("ISO_A3_EH")
        if not iso or iso == "-99":
            iso = props.get("ADM0_A3")
        if not iso or iso == "-99" or iso == "ATA":
            continue

        geom = shape(feat["geometry"])
        pt = geom.representative_point()
        countries[iso] = {
            "name": props.get("NAME", iso),
            "geom": geom,
            "lon": float(pt.x),
            "lat": float(pt.y),
        }
    return countries


def build_dataset(data_dir="data"):
    ensure_data(data_dir)
    countries = load_countries(data_dir)

    attacks = pd.read_csv(os.path.join(data_dir, "attacks.csv"))
    method = pd.read_csv(os.path.join(data_dir, "method.csv"))
    suicide = pd.read_csv(os.path.join(data_dir, "suicide.csv"))

    df = attacks.merge(method, on=["Entity", "Code", "Year"], how="left")
    df = df.merge(suicide, on=["Entity", "Code", "Year"], how="left")
    df = df[df["Code"].isin(countries.keys())].copy()
    df = df.fillna(0)

    df["lon"] = df["Code"].map(lambda c: countries[c]["lon"])
    df["lat"] = df["Code"].map(lambda c: countries[c]["lat"])
    df = df.sort_values(["Code", "Year"]).reset_index(drop=True)

    g = df.groupby("Code")
    df["lag1_attacks"] = g["Attacks"].shift(1)
    df["roll3_attacks"] = (g["Attacks"].shift(1) + g["Attacks"].shift(2) + g["Attacks"].shift(3)) / 3.0
    df["lag1_deaths"] = g["Deaths"].shift(1)
    df["lag1_injuries"] = g["Non-fatal injuries"].shift(1)
    df["lag1_bombing"] = g["Bombing"].shift(1)
    df["lag1_armed"] = g["Armed assault"].shift(1)
    df["lag1_suicide"] = g["Suicide terrorist attacks"].shift(1)
    df["high_risk"] = (df["Attacks"] >= 10).astype(int)

    clean = df.dropna(subset=FEATURE_COLS).copy().reset_index(drop=True)
    return df, clean, countries
