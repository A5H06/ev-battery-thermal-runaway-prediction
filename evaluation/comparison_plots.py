"""Charts for the model comparison. Run after compare.py and noise_test.py:
    python evaluation/comparison_plots.py
"""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluation.compare import LSTM, METRICS_DIR, MODELS, OUTPUT, TARGET, TEMP, XGB, load_predictions  # noqa: E402

FIGURES_DIR = ROOT / "documentation/figures"
COLORS = {XGB: "#257de0", LSTM: "#00b894", TEMP: "#f47230"}
MARKERS = {XGB: "o", LSTM: "s", TEMP: "^"}
INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
DASH = (0, (6, 4))
METRICS = {"precision": "Precision", "recall": "Recall", "f1": "F1", "roc_auc": "ROC-AUC", "pr_auc": "PR-AUC",
           "accuracy": "Accuracy", "false_alarm_rate": "False alarm rate\n(lower is better)"}
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Segoe UI", "DejaVu Sans"], "font.size": 10,
    "text.color": INK, "axes.edgecolor": AXIS, "axes.labelcolor": MUTED,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "axes.axisbelow": True,
    "axes.titlelocation": "left", "axes.titlesize": 11, "figure.dpi": 110, "savefig.dpi": 150,
})


def save(fig, name: str):
    fig.savefig(FIGURES_DIR / f"comparison_{name}.png")
    return fig


def metrics_chart():
    """Left: each model. Right: how far apart the two models are."""
    values = pd.read_csv(OUTPUT / "ranges.csv").set_index(["model", "metric"])
    gap = pd.read_csv(OUTPUT / "differences.csv").set_index(["comparison", "metric"]).loc["LSTM minus XGBoost"]
    rows = np.arange(len(METRICS))[::-1]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.4), sharey=True, width_ratios=[1.5, 1])
    for offset, name in zip((0.24, 0, -0.24), MODELS):
        v = values.loc[name].loc[list(METRICS)]
        axes[0].hlines(rows + offset, v["low"], v["high"], color=COLORS[name], lw=2)
        axes[0].plot(v["value"], rows + offset, MARKERS[name], ms=8, color=COLORS[name], mec="white", mew=1, label=name)
    axes[0].set(title="Score on all 75 experiments, with 95% range", xlim=(0, 1), xlabel="Score")
    axes[0].set_yticks(rows, METRICS.values())
    axes[0].tick_params(axis="y", labelcolor=INK, length=0)
    axes[0].legend(frameon=False, loc="lower right", bbox_to_anchor=(1, 0.0))
    d = gap.loc[list(METRICS)] * 100
    axes[1].axvline(0, color=INK, lw=1.2)
    axes[1].hlines(rows, d["low"].astype(float), d["high"].astype(float), color=MUTED, lw=2)
    axes[1].plot(d["value"], rows, "D", ms=8, color=MUTED, mec="white", mew=1)
    axes[1].set(title="LSTM minus XGBoost, with 95% range", xlim=(-6, 6), xlabel="Percentage points (0 = no difference)")
    axes[1].tick_params(axis="y", length=0)
    fig.tight_layout()
    return save(fig, "metrics")


def curves_chart():
    rows = load_predictions()
    y = rows[TARGET]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5))
    for name, short in MODELS.items():
        score, alarm = rows[f"score_{short}"], rows[f"alarm_{short}"]
        false_alarm, found, _ = roc_curve(y, score)
        precision, recall, _ = precision_recall_curve(y, score)
        axes[0].plot(false_alarm, found, color=COLORS[name], lw=2)
        axes[1].plot(recall, precision, color=COLORS[name], lw=2)
        dot = {"ms": 10, "color": COLORS[name], "mec": "white", "mew": 1.5, "zorder": 3}
        axes[0].plot(alarm[y == 0].mean(), alarm[y == 1].mean(), MARKERS[name], **dot,
                     label=f"{name} (AUC {roc_auc_score(y, score):.2f})")
        axes[1].plot(alarm[y == 1].mean(), y[alarm].mean(), MARKERS[name], **dot,
                     label=f"{name} (AUC {average_precision_score(y, score):.2f})")
    axes[0].set(title="ROC curve", xlabel="False alarm rate", ylabel="Recall")
    axes[1].set(title="Precision-recall curve", xlabel="Recall", ylabel="Precision", ylim=(0, 1.03))
    axes[0].legend(frameon=False, loc="lower right", title="Marker = alarm level used", alignment="left")
    axes[1].legend(frameon=False, loc="lower left", title="Marker = alarm level used", alignment="left")
    fig.tight_layout()
    return save(fig, "curves")


def lead_time_chart():
    """Each dot is one ignition."""
    tests = pd.read_csv(OUTPUT / "per_experiment.csv").query("ignited")
    x, y = tests["lead_time_xgb"], tests["lead_time_lstm"]
    low, high = min(x.min(), y.min()) - 15, max(x.max(), y.max()) + 15
    fig, ax = plt.subplots(figsize=(6.4, 6))
    ax.plot([low, high], [low, high], color=MUTED, lw=1.5, ls=DASH)
    ax.plot(x, y, "o", ms=8, color=INK, alpha=0.55, mec="white", mew=1)
    ax.text(0.04, 0.95, "LSTM warned first", transform=ax.transAxes, color=MUTED, va="top")
    ax.text(0.96, 0.05, "XGBoost warned first", transform=ax.transAxes, color=MUTED, ha="right")
    ax.set(xlim=(low, high), ylim=(low, high), aspect="equal", xlabel="XGBoost: warning time before ignition (s)",
           ylabel="LSTM: warning time before ignition (s)", title="Warning time for each of the 56 ignitions")
    fig.tight_layout()
    return save(fig, "lead_time")


def noise_chart():
    table = pd.read_csv(OUTPUT / "noise_test.csv").groupby(["model", "noise_c"]).mean()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    for ax, column, title in ((axes[0], "false_alarm_rate", "False alarm rate (lower is better)"),
                              (axes[1], "recall", "Recall (higher is better)")):
        for name in (XGB, LSTM):
            v = table.loc[name][column] * 100
            ax.plot(v.index, v, color=COLORS[name], lw=2, marker=MARKERS[name], ms=8, mec="white", mew=1, label=name)
        ax.set(title=title, xlabel="Simulated sensor noise, typical error (°C)", ylabel="% of readings")
    axes[0].set_ylim(0, 25)
    axes[1].set_ylim(75, 100)
    axes[0].legend(frameon=False, loc="lower right")
    fig.tight_layout()
    return save(fig, "noise")


def disagreement_chart():
    """The ignited cell and the saved cell on which the two models differ most."""
    rows, tests = load_predictions(), pd.read_csv(OUTPUT / "per_experiment.csv")
    levels = {XGB: json.loads((METRICS_DIR / "xgboost_results.json").read_text())["alarm_levels"],
              LSTM: json.loads((METRICS_DIR / "lstm_results.json").read_text())["alarm_levels"]}
    fig, axes = plt.subplots(2, 2, figsize=(12, 6), sharex="col", sharey="row", height_ratios=[1, 1.2])
    for col, (ignited, text) in enumerate([(True, "ignited"), (False, "did not ignite")]):
        worst = tests[tests["ignited"] == ignited].nlargest(1, "models_disagree").iloc[0]
        g = rows[rows["experiment_id"] == worst["experiment_id"]]
        axes[0, col].plot(g["time_s"], g["surface_temp_c"], color=INK, lw=2)
        axes[0, col].set_title(f"Exp {int(worst['experiment_id'])}: {text}")
        for name in (XGB, LSTM):
            level = levels[name][f"fold {int(worst['fold'])}"]["warning"] * 100
            axes[1, col].plot(g["time_s"], g[f"score_{MODELS[name]}"] * 100, color=COLORS[name], lw=2, label=name)
            axes[1, col].axhline(level, color=COLORS[name], lw=1.5, ls=DASH, label=f"{name} warning level")
        axes[1, col].set_xlabel("Time since the recording began (s)")
    axes[0, 0].set_ylabel("Surface temperature (°C)")
    axes[1, 0].set_ylabel("Risk score (0 to 100)")
    axes[1, 0].set_ylim(0, 103)
    axes[1, 0].legend(frameon=False, loc="upper left")
    fig.tight_layout()
    return save(fig, "disagreements")


if __name__ == "__main__":
    plt.switch_backend("Agg")
    for draw in (metrics_chart, curves_chart, lead_time_chart, noise_chart, disagreement_chart):
        draw()
        plt.close("all")
    print("Saved 5 charts to", FIGURES_DIR)
