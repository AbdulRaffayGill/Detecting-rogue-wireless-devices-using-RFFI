"""
make_figures.py - slide-ready figures and a short text analysis from the evaluation outputs.

  python3 make_figures.py --results results --runs runs --out figures

Reads metrics_*.json, results_*.npz, perdevice_*.csv (from evaluate.py) and runs/*/history.csv.
Writes to --out:
  fig1_roc_mean.png          mean ROC over seeds (band = +-1 std): same-day vs day 4, main method vs baselines
  fig2_auroc_drop.png        AUROC per variant on same-day, day 3 and day 4 (shows where the drop happens)
  fig3_strict_point.png      unknowns rejected when only 5% of known packets are rejected, per test set
  fig4_device_accuracy.png   per-device day-4 accuracy: most devices are either fine or completely lost
  fig5_device_scatter.png    per-device accuracy, day 3 vs day 4 and same-day vs day 4
  fig6_multipacket.png       day-4 AUROC and unknown rejection when deciding from k packets
  fig7_training.png          accuracy on days 1-2 vs day 3 during training (and the triplet collapse)
  analysis.txt               the numbers quoted in the slides
Figures whose inputs are missing are skipped.
"""
import argparse, glob, json, os, re
from collections import Counter
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
from sklearn.metrics import roc_curve

ap = argparse.ArgumentParser()
ap.add_argument("--results", default="results")
ap.add_argument("--runs", default="runs")
ap.add_argument("--out", default="figures")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)

# ---------- style: one palette, colour follows the model everywhere ----------
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
COL = {"embed": "#257de0", "softmax": "#f47230", "softmax_proto": "#00b894", "embed_triplet": "#f2a600"}
NAME = {"embed": "Ours: embedding (SupCon)", "softmax": "Baseline 1: softmax confidence",
        "softmax_proto": "Baseline 2: classifier + prototypes", "embed_aug": "Ours + phase augmentation",
        "softmax_aug": "Baseline 1 + phase aug.", "softmax_aug_proto": "Baseline 2 + phase aug.",
        "embed_es": "Ours, epoch picked on days 1-2", "embed_nocross": "Ours, same-day positives allowed",
        "embed_triplet": "Ours with triplet loss"}
ORDER = ["embed", "softmax", "softmax_proto", "embed_aug", "softmax_aug", "softmax_aug_proto",
         "embed_es", "embed_nocross", "embed_triplet"]
TESTS = [("same_day", "Same day (days 1-2)"), ("day3", "Day 3 (validation day)"), ("day4", "Day 4 (test day)")]
DAYCOL = {"same_day": "#84b9f3", "day3": "#338ced", "day4": "#1757ac"}   # one hue, light -> dark = later

plt.rcParams.update({
    "font.size": 11, "axes.titlesize": 12, "axes.titleweight": "bold", "axes.labelsize": 11,
    "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.edgecolor": GRID, "axes.linewidth": 1, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "lines.linewidth": 2, "lines.solid_capstyle": "round", "savefig.dpi": 200, "savefig.bbox": "tight",
})

def save(fig, name):
    fig.savefig(f"{a.out}/{name}", facecolor="white")
    plt.close(fig)
    print("saved", f"{a.out}/{name}")

# ---------- load ----------
M = [json.load(open(p)) for p in sorted(glob.glob(f"{a.results}/metrics_*.json"))]
assert M, f"no metrics in {a.results}"
for m in M:
    m.setdefault("variant", m["model"])
variants = sorted({m["variant"] for m in M}, key=lambda v: (ORDER.index(v) if v in ORDER else 99, v))
seeds = sorted({m["seed"] for m in M})
main = [v for v in ("embed", "softmax", "softmax_proto") if v in variants]

# final model = best VALIDATION accuracy (day 3 half A) among our variants; never chosen on a test set
VAL = {}
for v in variants:
    R = [m for m in M if m["variant"] == v and "validation" in m]
    if R:
        VAL[v] = float(np.mean([m["validation"]["day3A_identification_acc"] for m in R]))
_ours = {v: x for v, x in VAL.items() if v.startswith("embed")}
FINAL = max(_ours, key=_ours.get) if _ours else None
if FINAL and FINAL != "embed" and FINAL in variants:
    main = [v for v in ("embed", FINAL, "softmax", "softmax_proto") if v in variants]
    COL.setdefault(FINAL, "#6a4ce2")
    NAME[FINAL] = NAME.get(FINAL, FINAL) + " [final]"

def res(v, s):
    p = f"{a.results}/results_{v}_seed{s}.npz"
    return np.load(p) if os.path.exists(p) else None

def perdev(v):
    fs = sorted(glob.glob(f"{a.results}/perdevice_{v}_seed*.csv"))
    if not fs:
        return None
    out = []
    for f in fs:
        d = pd.read_csv(f)
        d["seed"] = int(re.search(r"_seed(\d+)\.csv$", f).group(1))
        out.append(d)
    return pd.concat(out, ignore_index=True)

def ms(vals):
    v = np.array(vals, float)
    return np.nanmean(v), (np.nanstd(v) if len(v) > 1 else 0.0)

lines = []          # analysis.txt
def note(s=""):
    print(s); lines.append(s)

# ---------- fig 1: mean ROC ----------
grid = np.linspace(0, 1, 201)
fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.6), sharey=True)
drawn = False
for ax, (test, title) in zip(axes, [TESTS[0], TESTS[2]]):
    pnum = {"same_day": 2, "day3": 4, "day4": 5}[test]
    for v in main:
        curves, aucs = [], []
        for s in seeds:
            r = res(v, s)
            if r is None:
                continue
            m = r["part"] == pnum
            fpr, tpr, _ = roc_curve(~r["is_known"][m], r["score"][m])
            curves.append(np.interp(grid, fpr, tpr))
            aucs.append(next(x for x in M if x["variant"] == v and x["seed"] == s)[test]["auroc"])
        if not curves:
            continue
        c = np.array(curves); mu, sd = c.mean(0), c.std(0)
        ax.fill_between(grid, mu - sd, mu + sd, color=COL[v], alpha=0.12, lw=0)
        ax.plot(grid, mu, color=COL[v], label=f"{NAME[v]}  (AUROC {np.mean(aucs):.3f})")
        drawn = True
    ax.plot([0, 1], [0, 1], color=INK2, lw=1, ls=(0, (6, 4)))
    ax.axvline(0.05, color=INK2, lw=1, ls=(0, (2, 3)))
    ax.text(0.065, 0.985, "5% of known\nwrongly rejected", color=INK2, fontsize=8.5, va="top")
    ax.set_title(title); ax.set_xlabel("known packets wrongly rejected (FPR)")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.0)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), fontsize=9)
axes[0].set_ylabel("unknown packets rejected (TPR)")
fig.suptitle(f"Rogue-device detection ROC, mean of {len(seeds)} splits (band = ±1 std)", fontsize=12, color=INK)
if drawn:
    save(fig, "fig1_roc_mean.png")
else:
    plt.close(fig)

# ---------- fig 2: AUROC per variant and test day (dot plot) ----------
fig, ax = plt.subplots(figsize=(9, 0.55 * len(variants) + 1.4))
for i, v in enumerate(variants):
    R = [m for m in M if m["variant"] == v]
    pts = []
    for test, _ in TESTS:
        mu, sd = ms([m[test]["auroc"] for m in R])
        pts.append(mu)
        ax.errorbar(mu, i, xerr=sd, fmt="o", ms=8, color=DAYCOL[test], mec="white", mew=1.5,
                    ecolor=DAYCOL[test], elinewidth=1.5, capsize=0, zorder=3)
    ax.plot([min(pts), max(pts)], [i, i], color=GRID, lw=3, zorder=1)
    ax.text(pts[2] - 0.006, i + 0.28, f"{pts[2]:.3f}", ha="center", fontsize=8.5, color=INK)
    ax.text(pts[0] + 0.006, i + 0.28, f"{pts[0]:.3f}", ha="center", fontsize=8.5, color=INK)
ax.set_yticks(range(len(variants)), [NAME.get(v, v) for v in variants])
ax.invert_yaxis()
ax.set_xlabel("AUROC, known vs unknown (mean over splits, bar = ±1 std)")
ax.grid(axis="y", visible=False)
for test, lab in TESTS:
    ax.plot([], [], "o", ms=8, color=DAYCOL[test], label=lab)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12 - 0.3 / len(variants)), ncol=3, fontsize=9)
ax.set_title("Every variant loses most of its accuracy as soon as the day changes")
save(fig, "fig2_auroc_drop.png")

# ---------- fig 3: strict operating point ----------
R_KEY = next(k for k in M[0]["day4"] if k.startswith("tpr_at"))
fig, ax = plt.subplots(figsize=(8.5, 4.2))
w = 0.8 / max(1, len(main))
for j, v in enumerate(main):
    R = [m for m in M if m["variant"] == v]
    for i, (test, _) in enumerate(TESTS):
        mu, sd = ms([m[test][R_KEY] for m in R])
        x = i + (j - (len(main) - 1) / 2) * w
        ax.bar(x, mu, width=w * 0.85, color=COL[v], label=NAME[v] if i == 0 else None, zorder=2)
        ax.errorbar(x, mu, yerr=sd, color=INK2, lw=1, capsize=0, zorder=3)
        ax.text(x, mu + sd + 0.012, f"{mu:.2f}", ha="center", fontsize=9, color=INK)
ax.set_xticks(range(3), [t[1] for t in TESTS])
ax.set_ylabel("unknown packets rejected")
ax.set_ylim(0, ax.get_ylim()[1] * 1.12); ax.grid(axis="x", visible=False)
ax.set_title("Strict setting: unknowns rejected when only 5% of known packets are rejected")
ax.legend(fontsize=9, loc="upper right")
save(fig, "fig3_strict_point.png")

# ---------- device-level analysis ----------
note("=" * 70)
note("DEVICE-LEVEL ANALYSIS (known devices, closed-set accuracy = nearest device is the right one)")
PD = {v: perdev(v) for v in main}
PD = {v: d for v, d in PD.items() if d is not None}
for v, d in PD.items():
    k4 = d[(d.role == "known") & (d.test == "day4")]
    acc = k4.closed_set_acc.astype(float)
    note(f"{NAME[v]}: day-4 devices with accuracy <10%: {(acc < 0.1).mean():.0%}, "
         f"10-80%: {((acc >= 0.1) & (acc <= 0.8)).mean():.0%}, >80%: {(acc > 0.8).mean():.0%}")
    lost = k4[acc < 0.1]
    unk4 = d[(d.role == "unknown") & (d.test == "day4")]
    note(f"   mean score of 'lost' known devices {lost.mean_score.mean():.3f} vs unknown devices "
         f"{unk4.mean_score.mean():.3f} vs well-recognised (>80%) {k4[acc > 0.8].mean_score.mean():.3f}")
    note(f"   'lost' devices still accepted (rejection rate <10%): {(lost.rejected_rate < 0.1).mean():.0%}")

if {"embed", "softmax"} <= PD.keys():
    a4 = [PD[v][(PD[v].role == "known") & (PD[v].test == "day4")][["tx", "seed", "closed_set_acc"]]
          .rename(columns={"closed_set_acc": v}) for v in ("embed", "softmax")]
    j = a4[0].merge(a4[1], on=["tx", "seed"])
    note(f"per-device day-4 accuracy, embed vs softmax (same split): r = {np.corrcoef(j.embed, j.softmax)[0, 1]:.2f}")
    allk = pd.concat([PD[v][(PD[v].role == "known") & (PD[v].test == "day4")] for v in ("embed", "softmax")])
    g = allk.groupby("tx").closed_set_acc.agg(["size", "max", "min"])
    always_lost = g[(g["size"] >= 3) & (g["max"] < 0.1)].index.tolist()
    always_ok = g[(g["size"] >= 3) & (g["min"] > 0.8)].index.tolist()
    note(f"devices lost (<10%) in EVERY run where known ({len(always_lost)}): {', '.join(always_lost)}")
    note(f"devices fine (>80%) in EVERY run where known ({len(always_ok)}): {', '.join(always_ok)}")

if "embed" in PD:
    d = PD["embed"][PD["embed"].role == "known"]
    piv = d.pivot_table(index=["tx", "seed"], columns="test", values="closed_set_acc").dropna()
    note(f"embed, per-device accuracy correlation: day 3 vs day 4 r = {np.corrcoef(piv.day3, piv.day4)[0, 1]:.2f}, "
         f"same-day vs day 4 r = {np.corrcoef(piv.same_day, piv.day4)[0, 1]:.2f}")
    lost4 = piv[piv.day4 < 0.1]
    note(f"   of devices lost on day 4, already lost (<10%) on day 3: {(lost4.day3 < 0.1).mean():.0%}; "
         f"their mean same-day accuracy: {lost4.same_day.mean():.2f}")

pairs = Counter()
for v in main:
    for f in glob.glob(f"{a.results}/confused_day4_{v}_seed*.csv"):
        for _, r in pd.read_csv(f).iterrows():
            if r.frac_of_true_device >= 0.3:
                pairs[(r.true_tx, r.predicted_tx)] += 1
note("day-4 confusions that take >=30% of a device's packets, counted over runs (true -> predicted: runs):")
note("   " + ", ".join(f"{t}->{p}: {n}" for (t, p), n in pairs.most_common(12)))

# ---------- fig 4: per-device day-4 accuracy histogram ----------
if PD:
    fig, axes = plt.subplots(1, len(PD), figsize=(4.2 * len(PD), 3.8), sharey=True, squeeze=False)
    bins = np.linspace(0, 1, 11)
    for ax, (v, d) in zip(axes[0], PD.items()):
        acc = d[(d.role == "known") & (d.test == "day4")].closed_set_acc.astype(float)
        h = np.histogram(acc, bins)[0] / len(acc)
        ax.bar(bins[:-1] + 0.05, h, width=0.085, color=COL[v], zorder=2)
        for x, y in zip(bins[:-1] + 0.05, h):
            if y >= 0.04:
                ax.text(x, y + 0.01, f"{y:.0%}", ha="center", fontsize=8.5, color=INK)
        ax.set_title(NAME[v], fontsize=10.5)
        ax.set_xlabel("day-4 accuracy of the device")
        ax.set_xticks([0, 0.5, 1], ["0%", "50%", "100%"]); ax.grid(axis="x", visible=False)
    axes[0][0].set_ylabel("share of known devices")
    axes[0][0].yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
    fig.suptitle("On day 4 a device is either still recognised or completely lost (all splits pooled)",
                 fontsize=12, color=INK, y=1.04)
    save(fig, "fig4_device_accuracy.png")

# ---------- fig 5: per-device scatter ----------
if "embed" in PD:
    d = PD["embed"][PD["embed"].role == "known"]
    piv = d.pivot_table(index=["tx", "seed"], columns="test", values="closed_set_acc").dropna()
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.4), sharey=True)
    rng = np.random.default_rng(0)
    for ax, (xcol, xl) in zip(axes, [("same_day", "same-day accuracy (days 1-2)"), ("day3", "day-3 accuracy")]):
        jx = rng.uniform(-0.008, 0.008, len(piv)); jy = rng.uniform(-0.008, 0.008, len(piv))
        ax.scatter(piv[xcol] + jx, piv.day4 + jy, s=30, color=COL["embed"], alpha=0.55, edgecolors="white", linewidths=1)
        ax.plot([0, 1], [0, 1], color=INK2, lw=1, ls=(0, (6, 4)))
        r = np.corrcoef(piv[xcol], piv.day4)[0, 1]
        ax.text(0.03, 0.94, f"r = {r:.2f}", transform=ax.transAxes, color=INK)
        ax.set_xlabel(xl); ax.set_xlim(-0.03, 1.03); ax.set_ylim(-0.03, 1.03)
    axes[0].set_ylabel("day-4 accuracy")
    fig.suptitle("Each dot is one known device in one split (our model)", fontsize=12, color=INK)
    save(fig, "fig5_device_scatter.png")

# ---------- fig 6: multi-packet ----------
if all("multi" in m for m in M):
    ks = sorted(M[0]["multi"], key=int)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4))
    fig.subplots_adjust(wspace=0.35)
    for ax, (key, yl) in zip(axes, [("auroc", "AUROC"), ("unknown_rejected", "unknowns rejected at threshold")]):
        for v in main:
            R = [m for m in M if m["variant"] == v]
            mu = [ms([m["multi"][k]["day4"][key] for m in R])[0] for k in ks]
            ax.plot([int(k) for k in ks], mu, "o-", color=COL[v], ms=7, mec="white", mew=1.5, label=NAME[v])
            ax.text(int(ks[-1]) + 0.3, mu[-1], f"{mu[-1]:.2f}", va="center", fontsize=9, color=INK)
        ax.set_xticks([int(k) for k in ks]); ax.set_xlabel("packets per decision (same transmitter)")
        ax.set_xlim(0, int(ks[-1]) + 2)
        ax.set_ylabel(yl); ax.grid(axis="x", visible=False)
    axes[0].legend(fontsize=9, loc="upper center", bbox_to_anchor=(1.15, -0.2), ncol=3)
    fig.suptitle("Deciding from several packets of the same transmitter (day 4)", fontsize=12, color=INK)
    save(fig, "fig6_multipacket.png")
    note("=" * 70)
    note("MULTI-PACKET (day 4, mean over splits)")
    for v in main:
        R = [m for m in M if m["variant"] == v]
        note(f"{NAME[v]}: " + " | ".join(
            f"k={k}: AUROC {ms([m['multi'][k]['day4']['auroc'] for m in R])[0]:.3f}, "
            f"unk rej {ms([m['multi'][k]['day4']['unknown_rejected'] for m in R])[0]:.2f}, "
            f"FRR {ms([m['multi'][k]['day4']['frr_known_rejected'] for m in R])[0]:.2f}" for k in ks))

# ---------- fig 7: training curves ----------
H = {}
for v in ("embed", "softmax", "embed_triplet"):
    p = f"{a.runs}/{v}_seed{seeds[0]}/history.csv"
    if os.path.exists(p):
        h = pd.read_csv(p)
        if "day3_acc" in h:
            H[v] = h
if H:
    from matplotlib.lines import Line2D
    STY = [("train_acc", (0, (1, 2)), "training packets"), ("es_acc", "-", "held-out packets, days 1-2"),
           ("day3_acc", (0, (5, 3)), "day 3 (validation day)")]
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    for v, h in H.items():
        for col, ls, _ in STY:
            if col in h:
                ax.plot(h.epoch, h[col], color=COL[v], ls=ls)
    ax.set_xlabel("epoch"); ax.set_ylabel("identification accuracy (known devices)")
    ax.set_ylim(0, 1.02); ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    l1 = ax.legend([Line2D([], [], color=COL[v]) for v in H], [NAME[v] for v in H], fontsize=8.5,
                   loc="upper left", bbox_to_anchor=(0, -0.15), title="model", title_fontsize=9)
    ax.add_artist(l1)
    ax.legend([Line2D([], [], color=INK2, ls=ls) for _, ls, _ in STY], [lab for _, _, lab in STY], fontsize=8.5,
              loc="upper right", bbox_to_anchor=(1, -0.15), title="measured on", title_fontsize=9)
    ax.set_title(f"Training (split {seeds[0]}): the gap between training days and a new day")
    save(fig, "fig7_training.png")

# ---------- model choice on validation, and rogue-detection confusion matrices ----------
note("=" * 70)
note("MODEL CHOICE - made on validation (day 3 half A, known devices) only, never on a test set")
for v, x in VAL.items():
    note(f"   {NAME.get(v, v):<45} validation identification accuracy {x:.3f}")
final = FINAL
if final:
    note(f"   -> final model: {NAME.get(final, final)} ({final})")
note("=" * 70)
note("DAY-4 ROGUE-DETECTION CONFUSION MATRIX at the threshold (positive = unknown), summed over splits")
for v in dict.fromkeys([final] + main):
    if v is None:
        continue
    R = [m for m in M if m["variant"] == v]
    if not R or "tp_unknown_rejected" not in R[0]["day4"]:
        continue
    c = {k: sum(m["day4"][k] for m in R) for k in ("tp_unknown_rejected", "fn_unknown_accepted",
                                                    "fp_known_rejected", "tn_known_accepted")}
    prec = c["tp_unknown_rejected"] / max(1, c["tp_unknown_rejected"] + c["fp_known_rejected"])
    rec = c["tp_unknown_rejected"] / max(1, c["tp_unknown_rejected"] + c["fn_unknown_accepted"])
    note(f"   {NAME.get(v, v)}: rogue rejected (TP) {c['tp_unknown_rejected']}, rogue accepted (FN) "
         f"{c['fn_unknown_accepted']}, known rejected (FP) {c['fp_known_rejected']}, known accepted (TN) "
         f"{c['tn_known_accepted']} | precision {prec:.2f}, recall {rec:.2f}")

# ---------- headline numbers ----------
note("=" * 70)
note("HEADLINE (mean ± std over splits)")
for v in variants:
    R = [m for m in M if m["variant"] == v]
    parts = []
    for test, _ in TESTS:
        mu, sd = ms([m[test]["auroc"] for m in R])
        parts.append(f"{test} AUROC {mu:.3f}±{sd:.3f}")
    mu, _ = ms([m["day4"]["frr_known_rejected"] for m in R])
    parts.append(f"day4 FRR {mu:.3f} (target 0.05)")
    note(f"{NAME.get(v, v):<38} " + " | ".join(parts))
open(f"{a.out}/analysis.txt", "w").write("\n".join(lines) + "\n")
print("saved", f"{a.out}/analysis.txt")
