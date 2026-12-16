"""
train.py - trains the embedding model (main) or the softmax baseline.

  python3 train.py --split splits_seed0.npz --model embed   --out runs/embed_seed0   --seed 0
  python3 train.py --split splits_seed0.npz --model softmax --out runs/softmax_seed0 --seed 0
  add --resume to continue from <out>/last.pt after a Colab disconnect.

Learns only from known devices, part 0 (train, days 1-2).
Model selection (--select):
  day3 (default) best epoch = highest identification accuracy on part 3 (day 3 half A, known
                 devices only). Day 3 is never trained on, so this picks the epoch that works best
                 on a NEW day. The same packets later set the threshold; day 4 stays untouched.
  es             old behaviour: accuracy on part 1 (early-stop packets from days 1-2).
Both accuracies are logged every epoch in history.csv so the two can be compared.

Saves <out>/last.pt every epoch, <out>/best.pt when the selection accuracy improves,
<out>/history.csv and <out>/train_info.json.
"""
import argparse, csv, json, os, time
import numpy as np
import torch
import torch.nn.functional as F
from common import (PART, set_seed, load_split, build_model, n_params, random_phase_rotation,
                    batch_hard_triplet, supcon, forward_all, prototypes, embed_scores)

ap = argparse.ArgumentParser()
ap.add_argument("--split", required=True)
ap.add_argument("--model", choices=["embed", "softmax"], default="embed")
ap.add_argument("--out", required=True)
ap.add_argument("--epochs", type=int, default=30)
ap.add_argument("--patience", type=int, default=10, help="stop after this many epochs without improvement")
ap.add_argument("--select", choices=["day3", "es"], default="day3",
                help="model selection: day3 = accuracy on day-3 half A (unseen day); es = days 1-2 early-stop split")
ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--wd", type=float, default=1e-4)
ap.add_argument("--n-dev", type=int, default=16, help="devices per batch (embed)")
ap.add_argument("--n-per", type=int, default=8, help="packets per device per batch (embed)")
ap.add_argument("--bs", type=int, default=128, help="batch size (softmax)")
ap.add_argument("--loss", choices=["supcon", "triplet", "triplet-soft"], default="supcon",
                help="embedding loss (supcon is the default; plain batch-hard triplet can collapse)")
ap.add_argument("--margin", type=float, default=0.2, help="triplet margin")
ap.add_argument("--temp", type=float, default=0.1, help="supcon temperature")
ap.add_argument("--no-cross-day", action="store_true", help="allow same-day positives (ablation)")
ap.add_argument("--aug", action="store_true", help="random carrier-phase rotation augmentation")
ap.add_argument("--seed", type=int, default=0, help="training seed (weights init + batch sampling)")
ap.add_argument("--resume", action="store_true")
a = ap.parse_args()

os.makedirs(a.out, exist_ok=True)
set_seed(a.seed)
dev_t = torch.device("cuda" if torch.cuda.is_available() else "cpu")

S = load_split(a.split)
X, dev, day, part, klab = S["X"], S["device"], S["day"], S["part"], S["known_label"]
known = S["known_devices"]
K = len(known)
tr = np.where(part == PART["train"])[0]
es = np.where(part == PART["early_stop"])[0]
d3 = np.where(part == PART["threshold"])[0]          # day 3 half A, known only
print(f"device={dev_t} | known devices={K} | train={len(tr)} early-stop={len(es)} day3-val={len(d3)} "
      f"| select={a.select} seed={a.seed}")

model = build_model(a.model, K).to(dev_t)
print(f"model={a.model} params={n_params(model):,}")
opt = torch.optim.Adam(model.parameters(), lr=a.lr, weight_decay=a.wd)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)

# ---------- batch sampler for metric learning ----------
# index[k][d] = train packet indices of known device k on day d (d = 0, 1)
index = {k: {d: tr[(dev[tr] == k) & (day[tr] == d)] for d in (0, 1)} for k in known}
rng = np.random.default_rng(a.seed)

def embed_batch():
    devs = rng.choice(known, a.n_dev, replace=False)
    h = a.n_per // 2
    idx = []
    for k in devs:
        if a.no_cross_day:
            pool = np.concatenate([index[k][0], index[k][1]])
            idx.append(rng.choice(pool, a.n_per, replace=len(pool) < a.n_per))
        else:  # half from day 1, half from day 2 -> every anchor has positives from the other day
            for d, n in ((0, h), (1, a.n_per - h)):
                p = index[k][d]
                idx.append(rng.choice(p, n, replace=len(p) < n))
    return np.concatenate(idx)

def to_dev(idx):
    x = torch.from_numpy(X[idx]).to(dev_t)
    return random_phase_rotation(x) if a.aug else x

# ---------- validation (known devices only) ----------
def validate():
    """Returns (acc on train, acc on early-stop split, acc on day-3 half A, mean spread).
    spread = embed: mean distance of a packet to its own device prototype (lower = tighter clusters;
             it is NOT a loss and can rise while accuracy improves); softmax: cross-entropy on day 3."""
    if a.model == "embed":
        e_tr = forward_all(model, X[tr], dev_t)
        P = prototypes(e_tr, dev[tr], known)
        accs = [float((embed_scores(e_tr, P, known)[1] == dev[tr]).mean())]
        for idx in (es, d3):
            e = forward_all(model, X[idx], dev_t)
            _, pred = embed_scores(e, P, known)
            accs.append(float((pred == dev[idx]).mean()))
        e3 = forward_all(model, X[d3], dev_t)
        spread = float(np.linalg.norm(e3 - P[klab[d3]], axis=1).mean())
    else:
        accs = [float((forward_all(model, X[tr], dev_t).argmax(1) == klab[tr]).mean())]
        for idx in (es, d3):
            logits = forward_all(model, X[idx], dev_t)
            accs.append(float((logits.argmax(1) == klab[idx]).mean()))
        spread = float(F.cross_entropy(torch.from_numpy(logits), torch.from_numpy(klab[d3])).item())
    return accs[0], accs[1], accs[2], spread

# ---------- resume ----------
start, best, history, train_time = 0, -1.0, [], 0.0
if a.resume and os.path.exists(f"{a.out}/last.pt"):
    ck = torch.load(f"{a.out}/last.pt", map_location=dev_t, weights_only=False)
    model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
    start, best, history, train_time = ck["epoch"] + 1, ck["best"], ck["history"], ck["train_time"]
    rng = np.random.default_rng(a.seed + start)
    print(f"resumed from epoch {start}")

sel_key = "day3_acc" if a.select == "day3" else "es_acc"
steps = max(1, len(tr) // (a.n_dev * a.n_per if a.model == "embed" else a.bs))
bad = 0
if history:
    best_ep = max(range(len(history)), key=lambda i: history[i][sel_key])
    bad = len(history) - 1 - best_ep

for ep in range(start, a.epochs):
    model.train()
    t0, tot = time.time(), 0.0
    perm = rng.permutation(tr)
    for s in range(steps):
        if a.model == "embed":
            idx = embed_batch()
            emb = model(to_dev(idx))
            yb = torch.from_numpy(dev[idx]).to(dev_t)
            db = torch.from_numpy(day[idx]).to(dev_t)
            if a.loss == "supcon":
                loss = supcon(emb, yb, db, a.temp, cross_day=not a.no_cross_day)
            else:
                loss = batch_hard_triplet(emb, yb, db, a.margin, cross_day=not a.no_cross_day,
                                          soft=a.loss == "triplet-soft")
        else:
            idx = perm[s * a.bs:(s + 1) * a.bs]
            loss = F.cross_entropy(model(to_dev(idx)), torch.from_numpy(klab[idx]).to(dev_t))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        tot += loss.item()
    sched.step()
    if dev_t.type == "cuda":
        torch.cuda.synchronize()
    ep_time = time.time() - t0
    train_time += ep_time

    tr_acc, es_acc, d3_acc, spread = validate()
    row = {"epoch": ep, "train_loss": tot / steps, "train_acc": tr_acc, "es_acc": es_acc, "day3_acc": d3_acc,
           "spread" if a.model == "embed" else "day3_ce": spread, "lr": opt.param_groups[0]["lr"], "sec": ep_time}
    history.append(row)
    improved = row[sel_key] > best
    if improved:
        best, bad = row[sel_key], 0
        torch.save({"model": model.state_dict(), "kind": a.model, "n_classes": K, "epoch": ep,
                    "args": vars(a), "split": a.split}, f"{a.out}/best.pt")
    else:
        bad += 1
    torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                "epoch": ep, "best": best, "history": history, "train_time": train_time},
               f"{a.out}/last.pt")
    print(f"ep {ep:2d} loss {row['train_loss']:.4f} | acc train {tr_acc:.3f} | held-out days1-2 {es_acc:.3f} | day3 {d3_acc:.3f} "
          f"| {ep_time:.1f}s {'*' if improved else ''}")
    if bad >= a.patience:
        print(f"early stop: no improvement for {a.patience} epochs")
        break

with open(f"{a.out}/history.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(history[0]))
    w.writeheader(); w.writerows(history)
best_ep = max(range(len(history)), key=lambda i: history[i][sel_key])
with open(f"{a.out}/train_info.json", "w") as f:
    json.dump({"train_time_sec": train_time, "epochs_run": len(history), "params": n_params(model),
               "best_epoch": best_ep, "best_sel_acc": best, "best_es_acc": history[best_ep]["es_acc"],
               "best_day3_acc": history[best_ep]["day3_acc"], "device": str(dev_t), **vars(a)}, f, indent=1)
print(f"done. train time {train_time:.0f}s, best {sel_key} {best:.3f} (epoch {best_ep}) -> {a.out}/best.pt")
