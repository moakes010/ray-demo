"""Draw docs/results.png from the measured runs saved in results/. Run from the repo root."""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
BASELINE, BLUE, PALE_BLUE = "#b4b4b4", "#257de0", "#a8cbf3"
AQUA, ORANGE = "#00b894", "#f47230"

demo = json.load(open("results/demo_full.json"))
k8s = {r["run"]: r for r in map(json.loads, open("results/kubernetes.jsonl"))}

plt.rcParams.update({
    "font.size": 10.5, "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "text.color": INK,
    "xtick.color": MUTED, "ytick.color": INK, "axes.titlesize": 12, "axes.titleweight": "bold",
    "axes.titlecolor": INK, "axes.titlelocation": "left", "axes.titlepad": 12,
    "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.7,
    "xtick.major.size": 0, "ytick.major.size": 0,
})
fig, ax = plt.subplots(1, 3, figsize=(16.5, 5.0), gridspec_kw={"wspace": 0.42, "width_ratios": [1, 1.05, 1.25]})

# 1. Kubernetes: same job on 1, 2 and 4 workers, and with a worker killed
a = ax[0]
bars = [("workers-1", "1 worker"), ("workers-2", "2 workers"), ("workers-4", "4 workers"),
        ("recovery", "2 workers,\none killed")]
seconds = [k8s[run]["seconds"] for run, _ in bars]
a.bar(range(4), seconds, width=0.55, color=[BLUE] * 3 + [PALE_BLUE])
for x, s in enumerate(seconds):
    a.text(x, s + 2, f"{s:.0f} s", ha="center", va="bottom")
a.set_xticks(range(4), [label for _, label in bars])
a.set_yticks([])
a.grid(False)
a.set_title("Kubernetes: same job, more workers")

# 2. Per stage: one core against Ray
a = ax[1]
names = {"1. fleet sim": "Simulate flights", "2. circuit fit": "Fit battery model",
         "3. features": "Build features", "4. model tuning": "Tune ML models",
         "5. stress test": "Stress test"}
stages = list(demo["timing_s"])
y = np.arange(len(stages))
serial = [demo["timing_s"][s]["serial_estimate"] for s in stages]
on_ray = [demo["timing_s"][s]["ray"] for s in stages]
a.barh(y - 0.19, serial, height=0.34, color=BASELINE, label="one core (estimated)")
a.barh(y + 0.19, on_ray, height=0.34, color=BLUE, label=f"Ray, {demo['cluster']['cpus']} CPUs")
for k in range(len(stages)):
    a.text(serial[k] + 2, y[k] - 0.19, f"{serial[k]:.0f}", va="center", fontsize=9.5)
    a.text(on_ray[k] + 2, y[k] + 0.19, f"{on_ray[k]:.0f}", va="center", fontsize=9.5)
a.set_yticks(y, [names[s] for s in stages])
a.invert_yaxis()
a.set_xticks([])
a.grid(False)
a.set_title("Full demo: seconds per stage")
a.legend(frameon=False, loc="lower right", bbox_to_anchor=(1.02, 0.02))

# 3. What training data does to the error
a = ax[2]
table = demo["stress_mae_s"]
labels = {"nominal": "normal", "cold": "cold", "heavy": "heavy\npayload", "aged": "aged\nbattery",
          "worst": "worst\ncase"}
x = np.arange(len(table))
series = [("physics", "physics only", BASELINE), ("fleet/ml", "ML, trained on all conditions", AQUA),
          ("nominal-only/ml", "ML, trained on normal flights", ORANGE)]
for j, (key, label, color) in enumerate(series):
    a.bar(x + (j - 1) * 0.27, [table[s][key] for s in table], width=0.24, color=color, label=label)
a.set_xticks(x, [labels[s] for s in table])
a.grid(axis="x", visible=False)
a.set_ylabel("average error, seconds")
a.set_ylim(0, max(table[s][key] for s in table for key, _, _ in series) * 1.45)
a.set_yticks(range(0, 151, 50))
a.set_title("Error predicting flight time left")
a.legend(frameon=False, loc="upper left", ncol=1, fontsize=9.5)

fig.savefig("docs/results.png", dpi=130, bbox_inches="tight", facecolor="white", pad_inches=0.25)
