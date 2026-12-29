"""Draw two figures from the cleaned NIST data.

Run build_nist_dataset.py first, then from the project folder:
    python data_preparation/plot_nist_dataset.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FIGURES = ROOT / "documentation/figures"
BLUE, ORANGE = "#257de0", "#f47230"
INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"

plt.rcParams.update({
    "font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 10, "text.color": INK,
    "axes.edgecolor": AXIS, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "lines.solid_capstyle": "round", "savefig.dpi": 150,
})


def plot_all_tests(experiments: pd.DataFrame, readings: pd.DataFrame) -> None:
    """Every test before its event, one panel per cell type and charge level."""
    fig, axes = plt.subplots(2, 4, figsize=(14, 7), sharex=True, sharey=True)
    for row, (cell, cathode) in enumerate([(18650, "NCA"), (21700, "NMC")]):
        for col, soc in enumerate([25, 50, 75, 100]):
            ax = axes[row, col]
            group = experiments[(experiments["cell_type"] == cell) & experiments["usable"]
                                & (experiments["soc_percent"] == soc)]
            for exp in group.itertuples():
                data = readings[(readings["experiment_id"] == exp.experiment_id) & readings["before_event"]]
                ignited = exp.paper_outcome != "no_ignition"
                color = ORANGE if ignited else BLUE
                ax.plot(data["time_s"], data["surface_temp_c"], color=color, lw=1.5, alpha=0.85)
                if ignited:
                    ax.plot(data["time_s"].iloc[-1], data["surface_temp_c"].iloc[-1], "o",
                            ms=8, color=color, mec="white", mew=1.5, zorder=3)
            ax.set_title(f"{cell} {cathode}, {soc}% charged ({len(group)} tests)", fontsize=10.5, loc="left")
    for ax in axes[1]:
        ax.set_xlabel("Time since heating began (s)")
    for ax in axes[:, 0]:
        ax.set_ylabel("Surface temperature (°C)")
    handles = [plt.Line2D([], [], color=ORANGE, marker="o", ms=8, mec="white", label="Ignited (dot = last reading before ignition)"),
               plt.Line2D([], [], color=BLUE, label="Did not ignite")]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.04, 0.945), ncol=2, frameon=False, labelcolor=INK)
    fig.suptitle("NIST heating tests: readings used for early warning", x=0.05, ha="left", fontsize=14, weight="semibold")
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(FIGURES / "nist_all_tests.png")
    plt.close(fig)


def plot_reheating_example(experiments: pd.DataFrame, readings: pd.DataFrame, exp_id: int = 30) -> None:
    """One 'no ignition' test, showing which part is left out and why."""
    exp = experiments[experiments["experiment_id"] == exp_id].iloc[0]
    data = readings[readings["experiment_id"] == exp_id]
    cut = int(exp["reheat_start_s"])
    fig, ax = plt.subplots(figsize=(10, 4.8))
    kept, dropped = data[data["time_s"] < cut], data[data["time_s"] >= cut]
    ax.plot(kept["time_s"], kept["surface_temp_c"], color=BLUE, lw=2, label="Kept")
    ax.plot(dropped["time_s"], dropped["surface_temp_c"], color=AXIS, lw=2, label="Left out")
    ax.axvline(cut, color=MUTED, lw=1.5, ls=(0, (6, 4)))
    ax.text(cut - 15, 420, f"Left out from {cut} s,\njust before reheating", ha="right", va="center", color=INK)
    ax.set_xlabel("Time since heating began (s)")
    ax.set_ylabel("Surface temperature (°C)")
    ax.legend(loc="upper left", frameon=False, labelcolor=INK)
    ax.set_title(f"Exp {exp_id}: no ignition in the test, then heated again until it burned",
                 loc="left", fontsize=13, weight="semibold")
    fig.tight_layout()
    fig.savefig(FIGURES / "nist_reheating_example.png")
    plt.close(fig)


if __name__ == "__main__":
    FIGURES.mkdir(parents=True, exist_ok=True)
    exps = pd.read_csv(ROOT / "datasets/cleaned/nist_experiments.csv")
    series = pd.read_csv(ROOT / "datasets/cleaned/nist_timeseries_clean.csv")
    plot_all_tests(exps, series)
    plot_reheating_example(exps, series)
    print("Saved 2 figures to", FIGURES)
