import os
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

from risk_data import FEATURE_COLS, build_dataset
from plots import make_historical_map, make_predicted_risk_map, make_evaluation_plot

SPLIT_YEAR = 2016


def main():
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    raw_df, model_df, countries = build_dataset("data")

    train_df = model_df[model_df["Year"] <= SPLIT_YEAR].copy()
    test_df = model_df[model_df["Year"] > SPLIT_YEAR].copy()

    X_train = train_df[FEATURE_COLS]
    y_train = train_df["high_risk"]
    X_test = test_df[FEATURE_COLS]
    y_test = test_df["high_risk"]

    clf = RandomForestClassifier(n_estimators=200, max_depth=8, random_state=42)
    clf.fit(X_train, y_train)

    y_prob = clf.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= 0.5).astype(int)

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_prob)

    persist_pred = (test_df["lag1_attacks"] >= 10).astype(int)
    persist_acc = accuracy_score(y_test, persist_pred)
    persist_f1 = f1_score(y_test, persist_pred)

    print(f"Countries matched: {raw_df['Code'].nunique()}")
    print(f"Train rows (<= {SPLIT_YEAR}): {len(train_df)} | Test rows (> {SPLIT_YEAR}): {len(test_df)}")
    print(f"Baseline (lag1 >= 10): Acc={persist_acc:.3f}, F1={persist_f1:.3f}")
    print(f"Random Forest Test   : Acc={acc:.3f}, Prec={prec:.3f}, Rec={rec:.3f}, F1={f1:.3f}, ROC-AUC={auc:.3f}")

    test_df["risk_prob"] = y_prob
    test_df["risk_pred"] = y_pred

    latest_year = int(test_df["Year"].max())
    latest_df = test_df[test_df["Year"] == latest_year].sort_values(
        ["risk_prob", "lag1_attacks"], ascending=[False, False]
    )

    os.makedirs("results", exist_ok=True)
    out_cols = ["Entity", "Code", "Year", "Attacks", "Deaths", "lag1_attacks", "roll3_attacks", "risk_prob", "risk_pred"]
    latest_df[out_cols].to_csv("results/country_risk_scores.csv", index=False)

    print(f"\nTop 10 Highest Predicted Risk Countries ({latest_year}):")
    for idx in range(min(10, len(latest_df))):
        row = latest_df.iloc[idx]
        print(f"  {row['Entity']} ({row['Code']}): P={row['risk_prob']:.3f}, actual={int(row['Attacks'])} attacks")

    make_historical_map(raw_df, countries)
    make_predicted_risk_map(latest_df, countries, latest_year)
    make_evaluation_plot(y_test, y_prob, y_pred, auc, FEATURE_COLS, clf.feature_importances_)
    print("\nSaved figures in figures/ and predictions in results/country_risk_scores.csv")


if __name__ == "__main__":
    main()
