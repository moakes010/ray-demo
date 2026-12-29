"""The two summary figures, in one shared style."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

INK, MUTED, GRID = "#1a1a19", "#6b6a64", "#e4e3dc"
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GRAY = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100",
                                             "#e87ba4", "#b9b8b0")
MODEL_COLOR = {"physics": AQUA, "ml": BLUE, "hybrid": ORANGE}
STYLE = {
    "font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "xtick.color": MUTED,
    "ytick.color": MUTED, "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlecolor": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.axisbelow": True,
    "grid.color": GRID, "grid.linewidth": 0.6,
}


def _six_panels(title):
    fig, ax = plt.subplots(2, 3, figsize=(15, 8.5))
    fig.suptitle(title, fontsize=13, fontweight="bold", color=INK, x=0.01, ha="left")
    return fig, ax


def _save(fig, path):
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _stage_times(a, timing):
    """Serial estimate against Ray for every stage that has both."""
    stages = [s for s, (serial, _) in timing.items() if serial is not None]
    y = np.arange(len(stages))
    serial = [timing[s][0] for s in stages]
    on_ray = [timing[s][1] for s in stages]
    a.barh(y + 0.2, serial, height=0.38, color=GRAY, label="serial (estimated)")
    a.barh(y - 0.2, on_ray, height=0.38, color=BLUE, label="Ray")
    for y0, s, r in zip(y, serial, on_ray):
        a.text(max(s, r), y0, f"  {s / r:.1f}x", va="center", color=INK)
    a.set_yticks(y, stages)
    a.invert_yaxis()
    a.set_xlim(0, max(serial + on_ray) * 1.25)
    a.set_xlabel("wall-clock seconds")
    a.set_title("Serial vs Ray, per stage")
    a.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2)
    a.grid(axis="y", visible=False)


@plt.rc_context(STYLE)
def plot_fleet(path, curves, timing, endurance, table, trace):
    fig, ax = _six_panels("UAV battery endurance on Ray")

    # A: fleet envelope
    a = ax[0, 0]
    names = list(endurance)
    a.boxplot([endurance[n] for n in names], widths=0.5,
              patch_artist=True, boxprops=dict(facecolor="#cde2fb", edgecolor=BLUE),
              medianprops=dict(color=BLUE, linewidth=2), whiskerprops=dict(color=BLUE),
              capprops=dict(color=BLUE), flierprops=dict(markeredgecolor=GRAY, markersize=3))
    a.set_xticks(np.arange(1, len(names) + 1), names)
    a.set_ylabel("flight time to cutoff (min)")
    a.set_title("1. Simulated fleet: endurance by condition")

    # B: Tune curves
    a = ax[0, 1]
    n_folds = max(len(c) for c in curves)
    for mae in curves:
        done = len(mae) == n_folds
        a.plot(np.arange(1, len(mae) + 1), mae, color=BLUE if done else GRAY, marker="o", ms=3,
               lw=1.2 if done else 0.8, alpha=0.9 if done else 0.6)
    a.set_xticks(np.arange(1, n_folds + 1))
    a.set_xlabel("cross-validation folds finished")
    a.set_ylabel("mean abs error (s)")
    a.set_title("4. Ray Tune: ASHA stops weak trials (GRAY)")

    # C: speedups
    _stage_times(ax[0, 2], timing)

    # D and E: error by scenario
    scen = list(table)
    x = np.arange(len(scen))
    for a, tag, title in [(ax[1, 0], "fleet", "5. Error, trained on the whole fleet"),
                          (ax[1, 1], "nominal-only", "5. Error, trained on nominal flights only")]:
        keys = [("physics", "physics"), (f"{tag}/ml", "ml"), (f"{tag}/hybrid", "hybrid")]
        for j, (key, name) in enumerate(keys):
            a.bar(x + (j - 1) * 0.27, [table[s][key] for s in scen], width=0.25,
                  color=MODEL_COLOR[name], label=name)
        a.set_xticks(x, scen)
        a.set_ylabel("mean abs error (s)")
        a.set_title(title)
        a.legend(frameon=False)
        a.grid(axis="x", visible=False)
    top = max(ax[1, 0].get_ylim()[1], ax[1, 1].get_ylim()[1])
    ax[1, 0].set_ylim(0, top)
    ax[1, 1].set_ylim(0, top)

    # F: one flight
    a = ax[1, 2]
    a.plot(trace["t_min"], trace["true"], color=INK, lw=2, label="true")
    for name in ["physics", "ml", "hybrid"]:
        a.plot(trace["t_min"], trace[name], color=MODEL_COLOR[name], lw=2, label=name)
    a.set_xlabel("elapsed flight time (min)")
    a.set_ylabel("predicted time remaining (min)")
    a.set_title("One worst-case flight, fleet-trained models")
    a.legend(frameon=False)

    _save(fig, path)


FAMILY = {"baseline": "baseline", "cruise": "cruise length", "power": "discharge power",
          "charge": "charging", "chamber": "temperature"}


def family(group):
    return next((v for k, v in FAMILY.items() if group.startswith(k)), "other")


@plt.rc_context(STYLE)
def plot_cmu(path, df, trial_mae, timing, table):
    fam_color = {"baseline": INK, "cruise length": BLUE, "discharge power": ORANGE,
                 "charging": AQUA, "temperature": YELLOW, "other": MAGENTA}
    fig, ax = _six_panels("CMU eVTOL battery dataset on Ray: predicting landing voltage")

    for a, col, label, title in [
        (ax[0, 0], "v_min_landing", "minimum landing voltage (V)", "Landing margin shrinks with age"),
        (ax[0, 1], "r0", "fitted R0 (ohm)", "Fitted ohmic resistance per cycle"),
    ]:
        seen = set()
        for cell, g in df.sort_values("cycle").groupby("cell"):
            fam = family(g["group"].iloc[0])
            y = g[col].rolling(9, center=True, min_periods=1).median()
            a.plot(g["cycle"], y, color=fam_color[fam], lw=1.2, alpha=0.85,
                   label=None if fam in seen else fam)
            seen.add(fam)
        a.set_xlabel("flight number")
        a.set_ylabel(label)
        a.set_title(title)
    ax[0, 0].legend(frameon=False, title="cell varies", fontsize=8, title_fontsize=8, loc="lower left")

    a = ax[0, 2]
    mae = np.array(trial_mae) * 1000
    a.scatter(np.arange(1, len(mae) + 1), mae, s=12, color=GRAY, label="candidate", linewidths=0)
    a.plot(np.arange(1, len(mae) + 1), np.minimum.accumulate(mae), color=BLUE, lw=1.8,
           label="best so far")
    a.set_yscale("log")
    a.set_xlabel("candidates scored")
    a.set_ylabel("physics landing-voltage MAE (mV)")
    a.set_title("Optuna search over circuit fits")
    a.legend(frameon=False)

    a = ax[1, 0]
    groups = list(table)
    ypos = np.arange(len(groups))
    for j, m in enumerate(["physics", "ml", "hybrid"]):
        a.barh(ypos + (j - 1) * 0.27, [table[g][m] for g in groups], height=0.25,
               color=MODEL_COLOR[m], label=m)
    a.set_yticks(ypos, groups)
    a.invert_yaxis()
    a.set_xlabel("MAE on held-out cells (mV)")
    a.set_title("Error by test condition")
    a.legend(frameon=False, loc="lower right")
    a.grid(axis="y", visible=False)

    a = ax[1, 1]
    y = df["v_min_landing"]
    lo, hi = y.min() - 0.05, y.max() + 0.05
    a.plot([lo, hi], [lo, hi], color=MUTED, lw=1, ls=":")
    a.scatter(y, df["pred_physics"], s=6, color=AQUA, alpha=0.35, label="physics", linewidths=0)
    a.scatter(y, df["pred_hybrid"], s=6, color=ORANGE, alpha=0.35, label="hybrid", linewidths=0)
    a.set_xlim(lo, hi)
    a.set_ylim(lo, hi)
    a.set_xlabel("actual minimum landing voltage (V)")
    a.set_ylabel("predicted (V)")
    a.set_title("Held-out cells: predicted vs actual")
    a.legend(frameon=False, markerscale=3)

    _stage_times(ax[1, 2], timing)
    _save(fig, path)
