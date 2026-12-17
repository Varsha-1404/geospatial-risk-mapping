import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.patches import Polygon
from matplotlib.collections import PatchCollection
import numpy as np
from sklearn.metrics import roc_curve, confusion_matrix


def get_polygon_patches(countries, values, cmap_name, norm):
    cmap = plt.get_cmap(cmap_name)
    patches = []
    face_colors = []

    for iso in countries:
        geom = countries[iso]["geom"]
        val = values.get(iso)
        if val is None or val <= 0:
            color = "#eef1f5"
        else:
            color = cmap(norm(val))

        if geom.geom_type == "Polygon":
            polys = [geom]
        else:
            polys = list(geom.geoms)

        for poly in polys:
            coords = list(poly.exterior.coords)
            patches.append(Polygon(coords, closed=True))
            face_colors.append(color)

    return patches, face_colors


def draw_world_base(ax, countries, values, cmap_name, norm, colorbar_label):
    patches, face_colors = get_polygon_patches(countries, values, cmap_name, norm)
    pc = PatchCollection(patches, linewidths=0.4, edgecolor="#94a3b8", zorder=2)
    pc.set_facecolor(face_colors)
    ax.add_collection(pc)

    ax.set_xlim(-175, 180)
    ax.set_ylim(-58, 84)
    ax.set_aspect("equal")
    ax.set_facecolor("#f8fafc")
    ax.set_xticks([])
    ax.set_yticks([])

    sm = plt.cm.ScalarMappable(cmap=plt.get_cmap(cmap_name), norm=norm)
    sm.set_array([])
    cbar = plt.colorbar(sm, ax=ax, fraction=0.025, pad=0.02)
    cbar.set_label(colorbar_label, fontsize=9.5)


def make_historical_map(raw_df, countries):
    os.makedirs("figures", exist_ok=True)
    totals = raw_df.groupby("Code")["Attacks"].sum()
    val_map = totals.to_dict()

    top12 = (
        raw_df.groupby(["Code", "Entity"])["Attacks"]
        .sum()
        .reset_index()
        .sort_values("Attacks", ascending=False)
        .head(12)
    )

    fig, (ax_map, ax_bar) = plt.subplots(
        2, 1, figsize=(12, 8.5), dpi=180, gridspec_kw={"height_ratios": [2.2, 1.1]}
    )

    max_val = max(1.0, float(totals.max()))
    norm = mcolors.LogNorm(vmin=1.0, vmax=max_val)
    draw_world_base(ax_map, countries, val_map, "YlOrRd", norm, "Total Recorded Attacks (log scale)")
    ax_map.set_title("Historical Global Terrorism Hotspots (1970 - 2021, GTD / OWID)", fontsize=13, pad=10)

    for idx in range(len(top12)):
        row = top12.iloc[idx]
        iso = row["Code"]
        if iso in countries:
            lon = countries[iso]["lon"]
            lat = countries[iso]["lat"]
            size = 25 + 140 * (float(row["Attacks"]) / max_val)
            ax_map.scatter([lon], [lat], s=size, color="#111827", alpha=0.55, edgecolors="#ffffff", linewidths=0.8, zorder=4)

    names = list(top12["Entity"])[::-1]
    counts = list(top12["Attacks"])[::-1]
    ax_bar.barh(names, counts, color="#dc2626", alpha=0.85)
    ax_bar.set_xlabel("Total Recorded Attacks (1970 - 2021)")
    ax_bar.set_title("Top 12 Highest-Frequency Countries")
    ax_bar.grid(axis="x", linestyle=":", alpha=0.5)
    for k in range(len(counts)):
        ax_bar.text(counts[k] + max_val * 0.01, k, f"{int(counts[k]):,}", va="center", fontsize=8.5)
    ax_bar.set_xlim(0, max_val * 1.12)

    fig.tight_layout()
    fig.savefig(os.path.join("figures", "1_historical_hotspots_map.png"))
    plt.close(fig)


def make_predicted_risk_map(latest_df, countries, latest_year):
    os.makedirs("figures", exist_ok=True)
    prob_map = {}
    for idx in range(len(latest_df)):
        row = latest_df.iloc[idx]
        prob_map[row["Code"]] = float(row["risk_prob"]) * 100.0

    top15 = latest_df.sort_values(["risk_prob", "lag1_attacks"], ascending=[False, False]).head(15)

    fig, (ax_map, ax_bar) = plt.subplots(
        2, 1, figsize=(12, 8.8), dpi=180, gridspec_kw={"height_ratios": [2.2, 1.2]}
    )

    norm = mcolors.Normalize(vmin=0.0, vmax=100.0)
    draw_world_base(ax_map, countries, prob_map, "OrRd", norm, "Predicted High-Risk Probability (%)")
    ax_map.set_title(
        f"Random Forest Geospatial Risk Map (Held-Out Year {int(latest_year)}: P(Attacks >= 10))",
        fontsize=13,
        pad=10,
    )

    names = list(top15["Entity"])[::-1]
    probs = [float(p) * 100.0 for p in list(top15["risk_prob"])[::-1]]
    actuals = list(top15["Attacks"])[::-1]

    bars = ax_bar.barh(names, probs, color="#ea580c", alpha=0.88)
    ax_bar.set_xlabel("Model Predicted High-Risk Probability (%)")
    ax_bar.set_title(f"Top 15 Predicted Highest-Risk Countries ({int(latest_year)})")
    ax_bar.set_xlim(0, 140)
    ax_bar.grid(axis="x", linestyle=":", alpha=0.5)

    for k in range(len(bars)):
        ax_bar.text(
            probs[k] + 1.5,
            k,
            f"{probs[k]:.1f}% (actual: {int(actuals[k])} attacks)",
            va="center",
            fontsize=8.2,
        )

    fig.tight_layout()
    fig.savefig(os.path.join("figures", "2_predicted_risk_map.png"))
    plt.close(fig)


def make_evaluation_plot(y_true, y_prob, y_pred, auc_score, feat_names, importances):
    os.makedirs("figures", exist_ok=True)
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    cm = confusion_matrix(y_true, y_pred)

    order = np.argsort(importances)
    sorted_names = [feat_names[i] for i in order]
    sorted_imp = [importances[i] for i in order]

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.6), dpi=180)

    axes[0].plot(fpr, tpr, color="#dc2626", linewidth=2.2, label=f"Random Forest (AUC = {auc_score:.3f})")
    axes[0].plot([0, 1], [0, 1], color="#64748b", linestyle="--", linewidth=1.2, label="Random Guess")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].set_title("ROC Curve (Test 2017 - 2021)")
    axes[0].grid(True, linestyle=":", alpha=0.5)
    axes[0].legend(loc="lower right", fontsize=8.5)

    axes[1].imshow(cm, cmap="Blues")
    labels = ["Low Risk (<10)", "High Risk (>=10)"]
    axes[1].set_xticks([0, 1])
    axes[1].set_yticks([0, 1])
    axes[1].set_xticklabels(labels, fontsize=8.5)
    axes[1].set_yticklabels(labels, fontsize=8.5)
    axes[1].set_xlabel("Predicted")
    axes[1].set_ylabel("Actual")
    axes[1].set_title("Confusion Matrix (Test 2017 - 2021)")
    max_cm = cm.max()
    for r in range(2):
        for c in range(2):
            txt_col = "white" if cm[r, c] > max_cm * 0.55 else "#111827"
            axes[1].text(c, r, str(cm[r, c]), ha="center", va="center", color=txt_col, fontsize=12, fontweight="bold")

    axes[2].barh(sorted_names, sorted_imp, color="#2563eb", alpha=0.85)
    axes[2].set_xlabel("Importance")
    axes[2].set_title("Random Forest Feature Importances")
    axes[2].grid(axis="x", linestyle=":", alpha=0.5)

    fig.tight_layout()
    fig.savefig(os.path.join("figures", "3_model_evaluation.png"))
    plt.close(fig)
