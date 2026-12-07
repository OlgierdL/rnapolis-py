import json, glob, re, sys
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

rows = []
for f in glob.glob("optuna_results_*.json"):
    d = json.load(open(f))
    m = re.search(r"\.(\w+Sampler)'", f)
    sampler = d.get("sampler") or (m.group(1) if m else "legacy (unlabelled)")
    if "dirs" in d:
        target, rho = "ALL", d["best_fisher_mean_spearman_rho"]
    else:
        target, rho = d["dir"], d["best_spearman_rho"]
    rows.append(dict(target=target, measure=d["measure"], sampler=sampler, rho=rho))
df = pd.DataFrame(rows)
df["abs_rho"] = df.rho.abs()

order = ["RandomSampler", "TPESampler", "GPSampler", "NSGAIIISampler", "test (unlabelled)"]
colors = ["#9aa0a6", "#4c78a8", "#e45756", "#54a24b", "#c9b037"]
measures = ["INF all", "LDDT", "TM_score", "RMSD"]
targets = sorted(t for t in df.target.unique() if t != "ALL")
if "ALL" in df.target.values:
    targets.append("ALL")

fig, axes = plt.subplots(2, 2, figsize=(13, 8), sharex=True)
w = 0.16
for ax, meas in zip(axes.flat, measures):
    sub = df[df.measure == meas]
    for i, (s, c) in enumerate(zip(order, colors)):
        v = [sub[(sub.target == t) & (sub.sampler == s)].abs_rho.mean() for t in targets]
        ax.bar(np.arange(len(targets)) + (i - 2) * w, v, w, label=s, color=c)
    ax.set_title(meas + (" (|ρ|, minimised)" if meas == "RMSD" else " (ρ)"))
    ax.set_xticks(range(len(targets))); ax.set_xticklabels(targets)
    ax.set_ylabel("best Spearman ρ"); ax.grid(axis="y", alpha=.3)
axes[0, 0].legend(fontsize=8)
fig.suptitle("Best Spearman correlation found by Optuna (500/2000 trials) per target / measure / sampler")
fig.tight_layout()
out = sys.argv[1]
fig.savefig(out, dpi=140)
print(df.groupby("sampler").abs_rho.mean().round(3))
print(df.loc[df.groupby(["measure","target"]).abs_rho.idxmax()].sampler.value_counts())
