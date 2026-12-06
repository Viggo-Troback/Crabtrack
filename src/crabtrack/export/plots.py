"""Summary plots written to <output>/plots/."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

PLOTS = {
    "trajectories": "Trajectory map (north up)",
    "direction_rose": "Direction rose (travel vs body heading)",
    "size_histogram": "Carapace width histogram",
    "speed_histogram": "Speed per crab",
    "size_vs_speed": "Carapace width vs speed",
}


def _color(cid):
    return plt.cm.hsv((cid * 0.618034) % 1.0)


def plot_trajectories(tracks: pd.DataFrame, ax):
    for cid, g in tracks.groupby("crab_id"):
        ax.plot(g["x_m"], g["y_m"], lw=1, color=_color(cid), alpha=0.8)
        ax.plot(g["x_m"].iloc[0], g["y_m"].iloc[0], "o", ms=3, color=_color(cid))
        ax.annotate(str(cid), (g["x_m"].iloc[-1], g["y_m"].iloc[-1]), fontsize=6, alpha=0.7)
    ax.set_aspect("equal")
    ax.set_xlabel("x / east (m)")
    ax.set_ylabel("y / north (m)")
    ax.set_title("Trajectories (dots = start)")
    ax.annotate("N", xy=(0.95, 0.95), xytext=(0.95, 0.83), xycoords="axes fraction",
                ha="center", fontsize=11, fontweight="bold",
                arrowprops=dict(arrowstyle="-|>", color="k"))
    ax.grid(alpha=0.3)


def plot_rose(tracks: pd.DataFrame, crabs: pd.DataFrame, fig):
    bins = np.radians(np.arange(0, 361, 15))
    for i, (col, title) in enumerate([("travel_dir_deg", "Travel direction"),
                                      ("body_heading_deg", "Body heading")]):
        ax = fig.add_subplot(1, 2, i + 1, projection="polar")
        ax.set_theta_zero_location("N")
        ax.set_theta_direction(-1)
        a = np.radians(tracks[col].dropna().to_numpy())
        if len(a):
            n, _ = np.histogram(a, bins)
            ax.bar(bins[:-1], n, width=np.radians(15), align="edge", alpha=0.7, edgecolor="k", lw=0.3)
        ax.set_title(title, pad=14)


def write_plots(tracks: pd.DataFrame, crabs: pd.DataFrame, selected: list[str], out_dir: Path) -> list[str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for name in selected:
        if tracks.empty:
            break
        if name == "direction_rose":
            fig = plt.figure(figsize=(9, 4.5))
            plot_rose(tracks, crabs, fig)
        else:
            fig, ax = plt.subplots(figsize=(7, 5.5))
            if name == "trajectories":
                plot_trajectories(tracks, ax)
            elif name == "size_histogram":
                ax.hist(crabs["carapace_width_mm"].dropna(), bins=20, edgecolor="k", alpha=0.8)
                ax.set_xlabel("Carapace width (mm)")
                ax.set_ylabel("Crabs")
                ax.set_title(f"Carapace width (n = {len(crabs)})")
            elif name == "speed_histogram":
                ax.hist(crabs["mean_speed_m_s"].dropna() * 100, bins=20, edgecolor="k", alpha=0.8)
                ax.set_xlabel("Mean speed (cm/s)")
                ax.set_ylabel("Crabs")
                ax.set_title("Mean speed per crab")
            elif name == "size_vs_speed":
                ax.scatter(crabs["carapace_width_mm"], crabs["mean_speed_m_s"] * 100, s=12)
                ax.set_xlabel("Carapace width (mm)")
                ax.set_ylabel("Mean speed (cm/s)")
                ax.set_title("Size vs speed")
                ax.grid(alpha=0.3)
            else:
                plt.close(fig)
                continue
        fig.tight_layout()
        path = out_dir / f"{name}.png"
        fig.savefig(path, dpi=130)
        plt.close(fig)
        written.append(f"plots/{name}.png")
    return written
