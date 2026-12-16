"""
summarize.py - mean +- std over seeds for every variant, from <dir>/metrics_*.json.
  python3 summarize.py --dir results
Writes <dir>/summary.csv (per-packet decisions) and <dir>/summary_multi.csv (k-packet decisions).
"""
import argparse, glob, json, csv
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--dir", default="results")
a = ap.parse_args()

runs = [json.load(open(p)) for p in sorted(glob.glob(f"{a.dir}/metrics_*.json"))]
assert runs, f"no metrics_*.json in {a.dir}"
for r in runs:
    r.setdefault("variant", r["model"])            # old metrics files have no variant field
d4 = runs[0]["day4"]
KEYS = ["auroc", "eer", next(k for k in d4 if k.startswith("tpr_at")),
        next((k for k in d4 if k.startswith("known_acc_at")), None),
        "frr_known_rejected", "unknown_rejected", "rogue_precision", "acc_accepted_known",
        "precision_accepted_known", "recall_accepted_known", "macro_f1_accepted_known", "open_set_acc"]
KEYS = [k for k in KEYS if k is not None and k in d4]
ORDER = ["embed", "softmax", "softmax_proto", "embed_aug", "softmax_aug", "softmax_aug_proto",
         "embed_es", "embed_nocross", "embed_triplet"]
variants = sorted({r["variant"] for r in runs}, key=lambda v: (ORDER.index(v) if v in ORDER else 99, v))

def ms(v):
    v = np.array(v, float)
    return f"{np.nanmean(v):.3f} ± {np.nanstd(v):.3f}" if len(v) > 1 else f"{v[0]:.3f}"

def table(rows, path):
    cols = list(rows[0])
    w = [max(len(c), *(len(str(r[c])) for r in rows)) for c in cols]
    print("  ".join(c.ljust(x) for c, x in zip(cols, w)))
    for r in rows:
        print("  ".join(str(r[c]).ljust(x) for c, x in zip(cols, w)))
    with open(path, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=cols); wr.writeheader(); wr.writerows(rows)
    print(f"saved {path}\n")

# ---------- validation: the only numbers used to choose a final model (Lecture 12: validation decides) ----------
vrows, best = [], None
for v in variants:
    R = [r for r in runs if r["variant"] == v and "validation" in r]
    if not R:
        continue
    acc = [r["validation"]["day3A_identification_acc"] for r in R]
    vrows.append({"variant": v, "day3A_val_identification_acc": ms(acc), "_mean": float(np.mean(acc))})
    if v.startswith("embed") and (best is None or np.mean(acc) > best[1]):
        best = (v, float(np.mean(acc)))
if vrows:
    print("VALIDATION (day 3 half A, known devices only) - used to choose the final model, never the test sets")
    for r in vrows:
        mark = "   <- final model (best validation among our variants)" if best and r["variant"] == best[0] else ""
        print(f"  {r['variant']:<20} {r['day3A_val_identification_acc']}{mark}")
    with open(f"{a.dir}/summary_validation.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=["variant", "day3A_val_identification_acc", "selected_final"])
        wr.writeheader()
        for r in vrows:
            wr.writerow({"variant": r["variant"], "day3A_val_identification_acc": r["day3A_val_identification_acc"],
                         "selected_final": bool(best and r["variant"] == best[0])})
    print()

rows = []
for v in variants:
    R = [r for r in runs if r["variant"] == v]
    seeds = sorted(r["seed"] for r in R)
    tt = [r["train_time_sec"] for r in R if "train_time_sec" in r]
    print(f"{v}: n={len(R)} params {R[0]['params']:,} | inference {np.mean([r['inference_ms_per_packet'] for r in R]):.3f} ms/packet"
          + (f" | train {np.mean(tt):.0f}s" if tt else ""))
    for test in ("same_day", "day3", "day4"):
        row = {"variant": v, "test": test + (" (validation day)" if test == "day3" else ""),
               "seeds": " ".join(map(str, seeds))}
        for k in KEYS:
            row[k] = ms([r[test][k] for r in R])
        rows.append(row)
print()
table(rows, f"{a.dir}/summary.csv")

mrows = []
for v in variants:
    R = [r for r in runs if r["variant"] == v and "multi" in r]
    if not R:
        continue
    for k in sorted(R[0]["multi"], key=int):
        for test in ("same_day", "day4"):
            row = {"variant": v, "packets_per_decision": k, "test": test}
            for key in ("auroc", "eer", "frr_known_rejected", "unknown_rejected", "acc_accepted_known", "open_set_acc"):
                row[key] = ms([r["multi"][k][test][key] for r in R])
            mrows.append(row)
if mrows:
    table(mrows, f"{a.dir}/summary_multi.csv")
