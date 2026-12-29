"""Charts for the XGBoost report. Run after evaluate.py, from the project folder:
    python xgboost_model/plots.py
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))    # the project folder
from xgboost_model.predict import FEATURE_NAMES, load_models  # noqa: E402
from xgboost_model.preprocessing import (FIGURES_DIR, METRICS_DIR, TEST_FOLD, TRAIN_FOLDS,  # noqa: E402
                                         WARNING_TARGET, load_training_data)
from xgboost_model.train import MAX_TREES, make_model  # noqa: E402

BLUE, ORANGE = "#257de0", "#f47230"
INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
DASH = (0, (6, 4))
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Segoe UI", "DejaVu Sans"], "font.size": 10,
    "text.color": INK, "axes.edgecolor": AXIS, "axes.labelcolor": MUTED,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "axes.axisbelow": True,
    "axes.titlelocation": "left", "axes.titlesize": 11, "figure.dpi": 110, "savefig.dpi": 150,
})


def load_predictions() -> pd.DataFrame:
    return pd.read_csv(METRICS_DIR / "xgboost_predictions.csv")


def training_curves():
    """Loss on the data used for fitting and on the held-out fold, averaged over folds."""
    config, _, _ = load_models()
    data, features = load_training_data(), config["features"]
    fitted, held_out = [], []
    for fold in TRAIN_FOLDS:
        fit, check = data[data["fold"] != fold], data[data["fold"] == fold]
        model = make_model(config["settings"], features, MAX_TREES)
        model.fit(fit[features], fit[WARNING_TARGET], verbose=False,
                  eval_set=[(fit[features], fit[WARNING_TARGET]), (check[features], check[WARNING_TARGET])])
        result = model.evals_result()
        fitted.append(result["validation_0"]["logloss"])
        held_out.append(result["validation_1"]["logloss"])
    trees, chosen = np.arange(1, MAX_TREES + 1), config["warning"]["n_trees"]
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    ax.plot(trees, np.mean(fitted, axis=0), color=ORANGE, lw=2, label="Data used for training")
    ax.plot(trees, np.mean(held_out, axis=0), color=BLUE, lw=2, label="Held-out fold")
    ax.axvline(chosen, color=MUTED, lw=1.5, ls=DASH)
    ax.annotate(f"Chosen: {chosen} trees", (chosen, 0.95), xycoords=("data", "axes fraction"),
                xytext=(6, 0), textcoords="offset points", va="top", color=MUTED)
    ax.set_xlabel("Number of trees")
    ax.set_ylabel("Log loss (lower is better)")
    ax.set_ylim(bottom=0)
    ax.legend(frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "xgb_training_curves.png")
    return fig


def confusion_matrix_chart():
    """Test set only."""
    rows = load_predictions().query("fold == @TEST_FOLD")
    counts = pd.crosstab(rows[WARNING_TARGET], rows["alarm_XGBoost"]).to_numpy()
    share = counts / counts.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(6, 4.6))
    ax.imshow(share, cmap=plt.matplotlib.colors.LinearSegmentedColormap.from_list("b", ["#ffffff", BLUE]), vmin=0, vmax=1.15)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{counts[i, j]:,}\n{share[i, j]:.1%} of row", ha="center", va="center", fontsize=12,
                    color="white" if share[i, j] > 0.6 else INK)
    ax.set_xticks([0, 1], ["No alarm", "Alarm"])
    ax.set_yticks([0, 1], ["No ignition\nwithin 180 s", "Ignition\nwithin 180 s"])
    ax.set_xlabel("XGBoost said")
    ax.set_ylabel("What happened")
    ax.grid(False)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)
    ax.set_title("Test set readings")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "xgb_confusion_matrix.png")
    return fig


def roc_and_pr_curves():
    """Held-out predictions for all 75 tests."""
    rows = load_predictions()
    y = rows[WARNING_TARGET]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5))
    for column, name, color in [("probability_warning", "XGBoost", BLUE), ("surface_temp_c", "Temperature alone", ORANGE)]:
        fpr, tpr, _ = roc_curve(y, rows[column])
        axes[0].plot(fpr, tpr, color=color, lw=2, label=f"{name} (AUC {roc_auc_score(y, rows[column]):.2f})")
        precision, recall, _ = precision_recall_curve(y, rows[column])
        axes[1].plot(recall, precision, color=color, lw=2, label=f"{name} (AUC {average_precision_score(y, rows[column]):.2f})")
    chosen = rows["alarm_XGBoost"]
    axes[0].plot(chosen[y == 0].mean(), chosen[y == 1].mean(), "o", ms=10, color=BLUE, mec="white", mew=2, label="XGBoost alarm level")
    axes[1].plot(chosen[y == 1].mean(), y[chosen].mean(), "o", ms=10, color=BLUE, mec="white", mew=2, label="XGBoost alarm level")
    axes[0].plot([0, 1], [0, 1], color=MUTED, lw=1.5, ls=DASH, label="Guessing")
    axes[1].axhline(y.mean(), color=MUTED, lw=1.5, ls=DASH, label=f"Guessing ({y.mean():.2f})")
    axes[0].set(title="ROC curve", xlabel="False alarm rate", ylabel="Recall")
    axes[1].set(title="Precision-recall curve", xlabel="Recall", ylabel="Precision", ylim=(0, 1.03))
    axes[0].legend(frameon=False, loc="lower right")
    axes[1].legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 0.22))
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "xgb_roc_pr.png")
    return fig


def shap_values() -> tuple[shap.Explanation, pd.DataFrame]:
    """SHAP on every tenth training reading. Neighbouring readings are nearly identical."""
    config, model, _ = load_models()
    rows = load_training_data().iloc[::10][config["features"]].rename(columns=FEATURE_NAMES)
    model.get_booster().feature_names = list(rows.columns)
    explanation = shap.TreeExplainer(model.get_booster())(rows)
    model.get_booster().feature_names = config["features"]
    return explanation, rows


def importance_and_shap():
    explanation, rows = shap_values()
    average = pd.Series(np.abs(explanation.values).mean(axis=0), index=rows.columns).sort_values()
    bars, ax = plt.subplots(figsize=(8, 3))
    ax.barh(average.index, average, color=BLUE, height=0.45)
    for i, v in enumerate(average):
        ax.text(v + average.max() * 0.012, i, f"{v:.2f}", va="center", color=INK)
    ax.tick_params(axis="y", labelcolor=INK, length=0)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Average effect on the prediction (mean absolute SHAP value)")
    bars.tight_layout()
    bars.savefig(FIGURES_DIR / "xgb_feature_importance.png")

    plt.figure()
    shap.plots.beeswarm(explanation, show=False, plot_size=(9, 4))
    summary = plt.gcf()
    plt.gca().set_xlabel("SHAP value (right = raises risk, left = lowers risk)")
    summary.tight_layout()
    summary.savefig(FIGURES_DIR / "xgb_shap_summary.png")
    return bars, summary


def example_tests(ignited: int = 10, saved: int = 45):
    """Risk over time for two test-set cells."""
    config, _, _ = load_models()
    rows = load_predictions()
    level = config["warning"]["threshold"] * 100
    fig, axes = plt.subplots(2, 2, figsize=(12, 6), sharex="col", sharey="row", height_ratios=[1, 1.1])
    for col, (exp_id, title) in enumerate([(ignited, f"Exp {ignited}: ignited"), (saved, f"Exp {saved}: heater stopped, did not ignite")]):
        g = rows[rows["experiment_id"] == exp_id]
        axes[0, col].plot(g["time_s"], g["surface_temp_c"], color=ORANGE, lw=2)
        axes[1, col].plot(g["time_s"], g["probability_warning"] * 100, color=BLUE, lw=2)
        axes[1, col].axhline(level, color=MUTED, lw=1.5, ls=DASH)
        axes[0, col].set_title(title)
        axes[1, col].set_xlabel("Time since the recording began (s)")
    ignition = int(rows.loc[rows["experiment_id"] == ignited, "time_s"].max()) + 1
    for ax in axes[:, 0]:
        ax.axvline(ignition, color=INK, lw=1.5)
    axes[0, 0].text(ignition - 8, 45, f"Ignition, {ignition} s", ha="right", color=INK)
    axes[1, 0].text(45, level + 3, f"Warning level, {level:.0f}", color=MUTED)
    axes[0, 0].set_ylabel("Surface temperature (°C)")
    axes[1, 0].set_ylabel("Risk score (0 to 100)")
    axes[1, 0].set_ylim(0, 103)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "xgb_examples.png")
    return fig


if __name__ == "__main__":
    plt.switch_backend("Agg")
    for draw in (training_curves, confusion_matrix_chart, roc_and_pr_curves, importance_and_shap, example_tests):
        draw()
        plt.close("all")
    print("Saved 6 charts to", FIGURES_DIR)
