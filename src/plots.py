"""Figures that prove the system learns. All saved as PNGs into outputs/."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from . import config  # noqa: E402
from .data_generator import TRUE_HOUR_BASE  # noqa: E402


def _rolling(x, w=7):
    x = np.asarray(x, dtype=float)
    if len(x) < w:
        return np.arange(len(x)), x
    r = np.convolve(x, np.ones(w) / w, mode="valid")
    return np.arange(w - 1, len(x)), r


def plot_cover_error(df, out):
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.plot(df["i"], df["abs_err"], alpha=0.30, color="tab:blue", label="daily |error|")
    xs, r = _rolling(df["abs_err"].values, 7)
    ax.plot(xs, r, lw=2.2, color="tab:red", label="7-day average")
    ax.set_xlabel("day"); ax.set_ylabel("|actual - predicted| covers")
    ax.set_title("Covers forecast error over time (should fall, then flatten)")
    ax.legend(); ax.grid(alpha=0.3); fig.tight_layout()
    fig.savefig(out, dpi=120); plt.close(fig)


def plot_weight_convergence(weight_history, true_weights, names, out,
                            pick=("hour_13", "hour_20", "weekend", "weather", "holiday")):
    fig, ax = plt.subplots(figsize=(9, 5))
    colors = plt.cm.tab10(np.linspace(0, 1, 10))
    for c, name in zip(colors, pick):
        j = names.index(name)
        ax.plot(weight_history[:, j], color=c, lw=1.8, label=f"{name}")
        ax.axhline(true_weights[j], color=c, ls="--", alpha=0.6)
    ax.set_xlabel("day"); ax.set_ylabel("coefficient value (covers)")
    ax.set_title("Learned coefficients (solid) converging to true values (dashed)")
    ax.legend(ncol=2, fontsize=8); ax.grid(alpha=0.3); fig.tight_layout()
    fig.savefig(out, dpi=120); plt.close(fig)


def plot_waste_shortage(df, out):
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for col, color, label in [
        ("waste_units", "tab:orange", "food waste (kg/day)"),
        ("shortage_units", "tab:purple", "shortage (kg/day)"),
    ]:
        ax.plot(df["i"], df[col], alpha=0.25, color=color)
        xs, r = _rolling(df[col].values, 7)
        ax.plot(xs, r, lw=2.2, color=color, label=label + " — 7-day avg")
    ax.set_xlabel("day"); ax.set_ylabel("kg / day")
    ax.set_title("Over-resourcing (waste) and under-resourcing (shortage) over time")
    ax.legend(); ax.grid(alpha=0.3); fig.tight_layout()
    fig.savefig(out, dpi=120); plt.close(fig)


def plot_hourly_profile(model, out):
    hours = config.HOURS
    learned = [model.weights[i] for i, _ in enumerate(hours)]
    true = [TRUE_HOUR_BASE[h] for h in hours]
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.plot(hours, true, "o--", color="tab:gray", label="true hourly base")
    ax.plot(hours, learned, "s-", color="tab:green", label="learned hourly base")
    ax.set_xlabel("hour of day"); ax.set_ylabel("baseline covers")
    ax.set_title("Learned vs true hourly demand profile (lunch & dinner peaks)")
    ax.set_xticks(hours); ax.legend(); ax.grid(alpha=0.3); fig.tight_layout()
    fig.savefig(out, dpi=120); plt.close(fig)


def make_all(result, outdir=None):
    outdir = outdir or config.OUTPUT_DIR
    outdir.mkdir(parents=True, exist_ok=True)
    df = result["log"]
    plot_cover_error(df, outdir / "cover_error.png")
    plot_weight_convergence(result["weight_history"], result["true_weights"],
                            result["feature_names"], outdir / "weight_convergence.png")
    plot_waste_shortage(df, outdir / "waste_shortage.png")
    plot_hourly_profile(result["model"], outdir / "hourly_profile.png")
    return ["cover_error.png", "weight_convergence.png",
            "waste_shortage.png", "hourly_profile.png"]
