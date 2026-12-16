"""
evaluate.py - open-set evaluation of one trained model on one split.

  python3 evaluate.py --split splits_seed0.npz --ckpt runs/embed_seed0/best.pt   --out results
  python3 evaluate.py --split splits_seed0.npz --ckpt runs/softmax_seed0/best.pt --out results               # baseline 1
  python3 evaluate.py --split splits_seed0.npz --ckpt runs/softmax_seed0/best.pt --out results --score proto # baseline 2

Scores
  embed checkpoint            distance to nearest prototype (64-d embedding)            -> variant "embed..."
  softmax ckpt, --score softmax  1 - max softmax  (baseline 1, closed-set classifier + confidence limit)
  softmax ckpt, --score proto    distance to nearest prototype of the classifier's 128-d backbone features
                                 (baseline 2: same enrolment + distance rule as our method, but trained with
                                 classification loss)                                        -> "..._proto"
Threshold = 95th percentile of known scores on part 3 (day 3 half A, known devices only).
Unknown = positive class for AUROC / EER / TPR@FPR.

Outputs in --out, tag = <variant>_seed<S> (variant = run folder name without _seed<S>, + _proto):
  metrics_<tag>.json   all numbers (per test set, plus multi-packet results)
  results_<tag>.npz    part, true_device, is_known, pred_device, score (parts 2-5)
  perdevice_<tag>.csv  per device and test set: rejection rate, accuracy, most common wrong name
  confused_day4_<tag>.csv  most frequent (true -> predicted) mistakes on day 4
  deploy_<tag>.npz     threshold, prototypes (for the demo)
  roc_<tag>.png, hist_<tag>.png
"""
import argparse, json, os, re, time, csv
from collections import Counter
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, roc_curve, precision_recall_fscore_support
from common import (PART, TEST_PARTS, load_split, build_model, n_params, forward_all, FeatureView,
                    prototypes, embed_scores, softmax_scores)

ap = argparse.ArgumentParser()
ap.add_argument("--split", required=True)
ap.add_argument("--ckpt", required=True)
ap.add_argument("--out", default="results")
ap.add_argument("--score", choices=["auto", "softmax", "proto"], default="auto",
                help="auto = distance for embed, 1-max softmax for softmax; proto = baseline 2 for softmax ckpt")
ap.add_argument("--q", type=float, default=95, help="threshold percentile of known scores on part 3")
ap.add_argument("--rate", type=float, default=0.05, help="operating point for TPR@FPR and known-accept@FAR")
ap.add_argument("--ks", type=int, nargs="+", default=[1, 5, 10], help="packets per decision (multi-packet)")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
dev_t = torch.device("cuda" if torch.cuda.is_available() else "cpu")

S = load_split(a.split)
X, dev, part, is_known = S["X"], S["device"], S["part"], S["is_known"]
known, names = S["known_devices"], S["tx_names"]
seed = int(S["seed"])
ck = torch.load(a.ckpt, map_location=dev_t, weights_only=False)
kind = ck["kind"]
model = build_model(kind, ck["n_classes"]).to(dev_t)
model.load_state_dict(ck["model"])
score_mode = ("proto" if kind == "embed" else "softmax") if a.score == "auto" else a.score
if kind == "embed" and score_mode == "softmax":
    raise SystemExit("--score softmax needs a softmax checkpoint")

run_dir = os.path.basename(os.path.dirname(os.path.abspath(a.ckpt)))
variant = re.sub(r"_seed\d+$", "", run_dir)
if kind == "softmax" and score_mode == "proto":
    variant += "_proto"
tag = f"{variant}_seed{seed}"
print(f"variant={variant} kind={kind} score={score_mode} seed={seed} best epoch={ck['epoch']}")

# ---------- scores ----------
net = FeatureView(model) if (kind == "softmax" and score_mode == "proto") else model
rows = np.where(np.isin(part, [2, 3, 4, 5]))[0]
t0 = time.time()
out = forward_all(net, X[rows], dev_t)
if dev_t.type == "cuda":
    torch.cuda.synchronize()
infer_ms = 1000 * (time.time() - t0) / len(rows)

P = None
if score_mode == "proto":
    tr = np.where(part == PART["train"])[0]
    P = prototypes(forward_all(net, X[tr], dev_t), dev[tr], known)       # enrolment from training packets
    score, pred = embed_scores(out, P, known)
else:
    score, pred = softmax_scores(out, known)

p_, t_, k_ = part[rows], dev[rows], is_known[rows]
np.savez(f"{a.out}/results_{tag}.npz", part=p_, true_device=t_, is_known=k_,
         pred_device=pred, score=score.astype(np.float32))

# ---------- threshold (known devices, day 3 half A only) ----------
thr = float(np.percentile(score[(p_ == 3) & k_], a.q))
print(f"threshold ({a.q:.0f}th pct of known scores on day-3 half A): {thr:.4f}")

def eer(y, s):
    fpr, tpr, _ = roc_curve(y, s)
    i = np.nanargmin(np.abs(fpr - (1 - tpr)))
    return float((fpr[i] + 1 - tpr[i]) / 2)

def open_set_metrics(s, t, pr, kn, thr):
    """s,t,pr,kn: score, true device, predicted device, is_known for one test set."""
    unk = ~kn
    fpr, tpr, _ = roc_curve(unk, s)                      # unknown = positive
    kfa, kacc, _ = roc_curve(kn, -s)                     # known = positive (proposal's metric)
    acc = kn & (s < thr)                                 # known and accepted
    rej = s >= thr
    r = {
        "n_known": int(kn.sum()), "n_unknown": int(unk.sum()),
        "auroc": float(roc_auc_score(unk, s)),
        "eer": eer(unk, s),
        f"tpr_at_fpr{a.rate:g}": float(np.interp(a.rate, fpr, tpr)),        # unknowns rejected when 5% of knowns rejected
        f"known_acc_at_far{a.rate:g}": float(np.interp(a.rate, kfa, kacc)),  # knowns accepted when 5% of unknowns accepted
        # at the day-3 threshold
        "frr_known_rejected": float(rej[kn].mean()),
        "far_unknown_accepted": float((~rej[unk]).mean()),
        "unknown_rejected": float(rej[unk].mean()),
        "rogue_precision": float(unk[rej].mean()) if rej.any() else float("nan"),   # rejected packets that really are unknown
        "closed_set_acc": float((pr[kn] == t[kn]).mean()),
        "acc_accepted_known": float((pr[acc] == t[acc]).mean()) if acc.any() else float("nan"),
    }
    if acc.any():
        p, rc, f1, _ = precision_recall_fscore_support(t[acc], pr[acc], labels=known, average="macro", zero_division=0)
        r.update(precision_accepted_known=float(p), recall_accepted_known=float(rc), macro_f1_accepted_known=float(f1))
    else:
        r.update(precision_accepted_known=float("nan"), recall_accepted_known=float("nan"),
                 macro_f1_accepted_known=float("nan"))
    ok = (acc & (pr == t)) | (unk & rej)
    r["open_set_acc"] = float(ok.mean())
    # rogue-detection confusion matrix at the threshold (positive = unknown / rogue)
    r.update(tp_unknown_rejected=int((unk & rej).sum()), fn_unknown_accepted=int((unk & ~rej).sum()),
             fp_known_rejected=int((kn & rej).sum()), tn_known_accepted=int((kn & ~rej).sum()))
    return r

M = {"variant": variant, "model": kind, "score": score_mode, "seed": seed, "threshold": thr,
     "threshold_percentile": a.q, "params": n_params(model), "inference_ms_per_packet": infer_ms,
     "best_epoch": ck["epoch"], "train_args": ck.get("args", {})}
info = os.path.join(os.path.dirname(a.ckpt), "train_info.json")
if os.path.exists(info):
    M["train_time_sec"] = json.load(open(info))["train_time_sec"]

# validation (day 3 half A, known devices only): the ONLY numbers used to choose between variants
mv = (p_ == 3) & k_
M["validation"] = {"day3A_identification_acc": float((pred[mv] == t_[mv]).mean()), "n": int(mv.sum())}

for name, p in TEST_PARTS.items():
    m = p_ == p
    M[name] = open_set_metrics(score[m], t_[m], pred[m], k_[m], thr)

# ---------- multi-packet decisions ----------
# Groups of k packets from the same transmitter (same test set) -> mean score, majority-vote name.
# The threshold is re-set the same way (95th pct of k-packet known scores on day 3 half A).
def group(mask, k, rng):
    gs, gt, gp, gk = [], [], [], []
    for d in np.unique(t_[mask]):
        idx = np.where(mask & (t_ == d))[0]
        idx = rng.permutation(idx)
        for j in range(len(idx) // k):
            g = idx[j * k:(j + 1) * k]
            gs.append(score[g].mean())
            gp.append(Counter(pred[g].tolist()).most_common(1)[0][0])
            gt.append(d); gk.append(k_[g[0]])
    return np.array(gs), np.array(gt), np.array(gp), np.array(gk, bool)

M["multi"] = {}
for k in a.ks:
    rng = np.random.default_rng(1000 + k)
    s3, _, _, k3 = group((p_ == 3) & k_, k, rng)
    thr_k = float(np.percentile(s3, a.q))
    M["multi"][str(k)] = {"threshold": thr_k}
    for name, p in TEST_PARTS.items():
        gs, gt, gp, gk = group(p_ == p, k, rng)
        r = open_set_metrics(gs, gt, gp, gk, thr_k)
        r["n_groups"] = int(len(gs))
        M["multi"][str(k)][name] = r

json.dump(M, open(f"{a.out}/metrics_{tag}.json", "w"), indent=1)
np.savez(f"{a.out}/deploy_{tag}.npz", threshold=thr, known_devices=known, tx_names=names,
         prototypes=P if P is not None else np.zeros((0,)), kind=kind, score_mode=score_mode)

R = f"tpr_at_fpr{a.rate:g}"; KA = f"known_acc_at_far{a.rate:g}"
print(f"\n{'':<10}{'AUROC':>7}{'EER':>7}{'TPR@5%':>8}{'KnAcc@5%':>10}{'FRR':>7}{'UnkRej':>8}{'AccAcc':>8}{'F1':>7}{'OpenAcc':>9}")
for name in TEST_PARTS:
    r = M[name]
    print(f"{name:<10}{r['auroc']:>7.3f}{r['eer']:>7.3f}{r[R]:>8.3f}{r[KA]:>10.3f}{r['frr_known_rejected']:>7.3f}"
          f"{r['unknown_rejected']:>8.3f}{r['acc_accepted_known']:>8.3f}{r['macro_f1_accepted_known']:>7.3f}{r['open_set_acc']:>9.3f}")
print("day 4, packets per decision:", "  ".join(
    f"k={k}: AUROC {M['multi'][str(k)]['day4']['auroc']:.3f}, unk rejected {M['multi'][str(k)]['day4']['unknown_rejected']:.3f}"
    for k in a.ks))
print(f"params {M['params']:,} | inference {infer_ms:.3f} ms/packet")

# ---------- per-device table (all test sets) ----------
inv_name = lambda d: str(names[d])
with open(f"{a.out}/perdevice_{tag}.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["tx", "device_id", "role", "test", "n", "rejected_rate", "acc_when_accepted",
                "closed_set_acc", "mean_score", "top_wrong_pred", "top_wrong_frac"])
    for name, p in TEST_PARTS.items():
        for d in np.unique(t_[p_ == p]):
            m = (p_ == p) & (t_ == d)
            kn = bool(k_[m][0])
            accm = m & (score < thr)
            wrong = pred[m][pred[m] != d] if kn else pred[m]
            top, frac = ("", "")
            if len(wrong):
                c, n = Counter(wrong.tolist()).most_common(1)[0]
                top, frac = inv_name(c), round(n / m.sum(), 3)
            w.writerow([inv_name(d), int(d), "known" if kn else "unknown", name, int(m.sum()),
                        round(float((score[m] >= thr).mean()), 3),
                        round(float((pred[accm] == d).mean()), 3) if (kn and accm.any()) else "",
                        round(float((pred[m] == d).mean()), 3) if kn else "",
                        round(float(score[m].mean()), 4), top, frac])

# ---------- most confused pairs on day 4 (known devices) ----------
m = (p_ == 5) & k_
pairs = Counter(zip(t_[m][pred[m] != t_[m]].tolist(), pred[m][pred[m] != t_[m]].tolist()))
n_true = Counter(t_[m].tolist())
with open(f"{a.out}/confused_day4_{tag}.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["true_tx", "predicted_tx", "n_packets", "frac_of_true_device"])
    for (t, q), n in pairs.most_common(20):
        w.writerow([inv_name(t), inv_name(q), n, round(n / n_true[t], 3)])

# ---------- plots (per run; slide figures come from make_figures.py) ----------
label = {"same_day": "same-day (days 1-2)", "day3": "day 3", "day4": "day 4 (cross-day)"}
xl = "distance to nearest prototype" if score_mode == "proto" else "1 - max softmax"

plt.figure(figsize=(5, 5))
for name, p in TEST_PARTS.items():
    m = p_ == p
    fpr, tpr, _ = roc_curve(~k_[m], score[m])
    plt.plot(fpr, tpr, label=f"{label[name]} AUROC={M[name]['auroc']:.3f}")
plt.plot([0, 1], [0, 1], "k:", lw=0.8)
plt.xlabel("FPR (known flagged unknown)"); plt.ylabel("TPR (unknown rejected)")
plt.title(f"ROC, {variant} (seed {seed})"); plt.legend(loc="lower right", fontsize=8)
plt.tight_layout(); plt.savefig(f"{a.out}/roc_{tag}.png", dpi=150); plt.close()

fig, ax = plt.subplots(1, 3, figsize=(14, 3.6), sharex=True)
bins = np.linspace(score.min(), score.max(), 60)
for i, (name, p) in enumerate(TEST_PARTS.items()):
    m = p_ == p
    ax[i].hist(score[m & k_], bins, alpha=0.6, density=True, label="known")
    ax[i].hist(score[m & ~k_], bins, alpha=0.6, density=True, label="unknown")
    ax[i].axvline(thr, color="k", ls="--", label="threshold")
    ax[i].set_title(label[name]); ax[i].set_xlabel(xl)
ax[0].legend()
plt.tight_layout(); plt.savefig(f"{a.out}/hist_{tag}.png", dpi=150); plt.close()
print(f"saved to {a.out}/ (*_{tag}.*)")
