"""
verify_wisig.py - checks the 4 assumptions on the EXTRACTED file (from extract_rx_stream.py).
Usage:  python3 verify_wisig.py ManyTx_rx18-2.pkl [--min12 40] [--min3 25] [--min4 20]
Layout expected: data[tx][0][day] -> array (N, 256, 2). Saves tx_day_counts.csv.
"""
import pickle, sys, argparse
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("path")
ap.add_argument("--min12", type=int, default=40)   # days 1+2 combined (70/10/20 split)
ap.add_argument("--min3", type=int, default=25)    # day 3 (halved)
ap.add_argument("--min4", type=int, default=20)    # day 4
a = ap.parse_args()

with open(a.path, "rb") as f:
    D = pickle.load(f)

data, tx_list, rx_list, dates = D["data"], D["tx_list"], D["rx_list"], D["capture_date_list"]
print("=== STRUCTURE ===")
print("keys:", list(D.keys()))
print(f"n_tx={len(tx_list)} rx={rx_list} dates={dates} max_sig={D.get('max_sig')}")

def get(t, d):
    x = data[t][0][d]
    return x if (x is not None and len(x)) else None

n_days = len(dates)
counts = np.zeros((len(tx_list), n_days), dtype=int)
shape_seen = None
for t in range(len(tx_list)):
    for d in range(n_days):
        x = get(t, d)
        if x is not None:
            counts[t, d] = len(x)
            shape_seen = x.shape[1:]

print("\n=== CHECK 4: receiver filtering ===")
print("packet shape:", shape_seen, "(expect (256, 2))")
has_all = (counts > 0).all(1)
print(f"tx with any packets: {(counts.sum(1) > 0).sum()}")
print(f"tx with packets on all {n_days} days: {has_all.sum()}  (proposal says 139)")

print("\n=== CHECK 2: packets per device per day ===")
ok = has_all & (counts[:, 0] + counts[:, 1] >= a.min12) & (counts[:, 2] >= a.min3) & (counts[:, 3] >= a.min4)
print(f"thresholds: days1+2>={a.min12}, day3>={a.min3}, day4>={a.min4}")
print(f"devices passing: {ok.sum()}")
for name, col in [("day1", counts[:, 0]), ("day2", counts[:, 1]), ("day3", counts[:, 2]), ("day4", counts[:, 3])]:
    v = col[has_all]
    print(f"  {name}: min={v.min()} p10={np.percentile(v,10):.0f} median={np.median(v):.0f} max={v.max()}")
print("devices passing if every day >= m:")
for m in (10, 20, 30, 40, 50):
    print(f"  m={m}: {(has_all & (counts.min(1) >= m)).sum()}")
np.savetxt("tx_day_counts.csv", counts, fmt="%d", delimiter=",", header="day1,day2,day3,day4", comments="")
print("saved tx_day_counts.csv (row i = tx_list[i])")

print("\n=== CHECK 1: is packet order preserved? ===")
def feats(x):
    z = x[..., 0] + 1j * x[..., 1]
    pwr = np.log(np.mean(np.abs(z) ** 2, axis=1) + 1e-12)
    ph = np.unwrap(np.angle(z[:, 20:120]), axis=1)
    slope = np.polyfit(np.arange(100), ph.T, 1)[0]
    return pwr, slope

def lag1(v):
    v = v - v.mean()
    d = np.sum(v * v)
    return np.sum(v[:-1] * v[1:]) / d if d > 0 else 0.0

rng = np.random.default_rng(0)
obs, shuf = [], []
tx_ids = np.where(ok)[0][:40]
for t in tx_ids:
    for d in range(n_days):
        x = get(t, d)
        if x is None or len(x) < 20:
            continue
        for f in feats(x):
            obs.append(lag1(f))
            shuf.append(lag1(rng.permutation(f)))
obs, shuf = np.array(obs), np.array(shuf)
print(f"lag-1 autocorr: observed median={np.median(obs):.3f}, shuffled median={np.median(shuf):.3f}")
if np.median(obs) > 0.15 and np.median(obs) > 3 * abs(np.median(shuf)) + 0.05:
    print("-> LIKELY ORDERED (time-contiguous). Block split is justified.")
else:
    print("-> NO evidence of order. Assume shuffled: random split, state as limitation.")

dup = 0
for t in tx_ids[:10]:
    x = get(t, 0)
    if x is not None:
        dup += len(x) - len(np.unique(x.reshape(len(x), -1), axis=0))
print("exact duplicate packets (first 10 tx, day 1):", dup)

print("\n=== CHECK 3: chipset metadata ===")
extra = [k for k in D.keys() if k not in ("data", "tx_list", "rx_list", "capture_date_list", "max_sig")]
print("extra keys:", extra if extra else "NONE")
print("first 5 tx names:", tx_list[:5])
print("-> The pickle has no chipset info. Find a tx-to-chipset table in the WiSig paper/site;")
print("   if absent, use a random known/unknown split with 3 seeds and state the limitation.")
