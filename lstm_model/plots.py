"""Charts for the LSTM report. Run after evaluate.py, from the project folder:
    python lstm_model/plots.py
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))    # the project folder
from lstm_model.predict import load_model  # noqa: E402
from lstm_model.preprocessing import METRICS_DIR, ROOT, TEST_FOLD  # noqa: E402

FIGURES_DIR = ROOT / "documentation/figures"
TARGET = "ignition_within_180s"
GREEN, ORANGE = "#00b894", "#f47230"      # LSTM, and everything it is compared with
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
    return pd.read_csv(METRICS_DIR / "lstm_predictions.csv")


def training_curves():
    """Loss after each epoch, one panel per validation fold."""
    history = pd.read_csv(METRICS_DIR / "lstm_training_history.csv")
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.8), sharey=True)
    for ax, (fold, h) in zip(axes, history.groupby("fold")):
        ax.plot(h["epoch"], h["training_loss"], color=ORANGE, lw=2, label="Training (180 s and 60 s together)")
        ax.plot(h["epoch"], h["validation_loss"], color=GREEN, lw=2, label="Held-out fold (180 s)")
        ax.axvline(h.loc[h["validation_loss"].idxmin(), "epoch"], color=MUTED, lw=1.5, ls=DASH, label="Best epoch")
        ax.set(title=f"Fold {fold} held out", xlabel="Epoch")
    axes[0].set_ylabel("Log loss (lower is better)")
    axes[0].set_ylim(bottom=0)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper left", ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(FIGURES_DIR / "lstm_training_curves.png")
    return fig


def confusion_matrix_chart():
    """Test set only."""
    rows = load_predictions().query("fold == @TEST_FOLD")
    counts = pd.crosstab(rows[TARGET], rows["alarm_LSTM"]).to_numpy()
    share = counts / counts.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(6, 4.6))
    ax.imshow(share, cmap=LinearSegmentedColormap.from_list("g", ["#ffffff", GREEN]), vmin=0, vmax=1.3)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{counts[i, j]:,}\n{share[i, j]:.1%} of row", ha="center", va="center", fontsize=12)
    ax.set_xticks([0, 1], ["No alarm", "Alarm"])
    ax.set_yticks([0, 1], ["No ignition\nwithin 180 s", "Ignition\nwithin 180 s"])
    ax.set(title="Test set readings", xlabel="LSTM said", ylabel="What happened")
    ax.grid(False)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "lstm_confusion_matrix.png")
    return fig


def roc_and_pr_curves():
    """Held-out predictions for all 75 tests."""
    rows = load_predictions()
    y, alarm = rows[TARGET], rows["alarm_LSTM"]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5))
    for column, name, color in [("probability_warning", "LSTM", GREEN), ("surface_temp_c", "Temperature alone", ORANGE)]:
        fpr, tpr, _ = roc_curve(y, rows[column])
        axes[0].plot(fpr, tpr, color=color, lw=2, label=f"{name} (AUC {roc_auc_score(y, rows[column]):.2f})")
        precision, recall, _ = precision_recall_curve(y, rows[column])
        axes[1].plot(recall, precision, color=color, lw=2,
                     label=f"{name} (AUC {average_precision_score(y, rows[column]):.2f})")
    dot = {"ms": 10, "color": GREEN, "mec": "white", "mew": 2, "label": "LSTM alarm level"}
    axes[0].plot(alarm[y == 0].mean(), alarm[y == 1].mean(), "o", **dot)
    axes[1].plot(alarm[y == 1].mean(), y[alarm].mean(), "o", **dot)
    axes[0].plot([0, 1], [0, 1], color=MUTED, lw=1.5, ls=DASH, label="Guessing")
    axes[1].axhline(y.mean(), color=MUTED, lw=1.5, ls=DASH, label=f"Guessing ({y.mean():.2f})")
    axes[0].set(title="ROC curve", xlabel="False alarm rate", ylabel="Recall")
    axes[1].set(title="Precision-recall curve", xlabel="Recall", ylabel="Precision", ylim=(0, 1.03))
    axes[0].legend(frameon=False, loc="lower right")
    axes[1].legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 0.22))
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "lstm_roc_pr.png")
    return fig


def example_tests(ignited: int = 10, saved: int = 45):
    """Risk over time for two test-set cells, the same two as in the XGBoost report."""
    level = load_model()[0]["warning"]["threshold"] * 100
    rows = load_predictions()
    fig, axes = plt.subplots(2, 2, figsize=(12, 6), sharex="col", sharey="row", height_ratios=[1, 1.1])
    titles = {ignited: f"Exp {ignited}: ignited", saved: f"Exp {saved}: heater stopped, did not ignite"}
    for col, (exp_id, title) in enumerate(titles.items()):
        g = rows[rows["experiment_id"] == exp_id]
        axes[0, col].plot(g["time_s"], g["surface_temp_c"], color=ORANGE, lw=2)
        axes[1, col].plot(g["time_s"], g["probability_warning"] * 100, color=GREEN, lw=2)
        axes[1, col].axhline(level, color=MUTED, lw=1.5, ls=DASH)
        axes[0, col].set_title(title)
        axes[1, col].set_xlabel("Time since the recording began (s)")
    ignition = int(rows.loc[rows["experiment_id"] == ignited, "time_s"].max()) + 1
    for ax in axes[:, 0]:
        ax.axvline(ignition, color=INK, lw=1.5)
    axes[0, 0].text(ignition - 8, 45, f"Ignition, {ignition} s", ha="right")
    axes[1, 0].text(45, level + 3, f"Warning level, {level:.0f}", color=MUTED)
    axes[0, 0].set_ylabel("Surface temperature (°C)")
    axes[1, 0].set_ylabel("Risk score (0 to 100)")
    axes[1, 0].set_ylim(0, 103)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "lstm_examples.png")
    return fig


if __name__ == "__main__":
    plt.switch_backend("Agg")
    for draw in (training_curves, confusion_matrix_chart, roc_and_pr_curves, example_tests):
        draw()
        plt.close("all")
    print("Saved 4 charts to", FIGURES_DIR)
