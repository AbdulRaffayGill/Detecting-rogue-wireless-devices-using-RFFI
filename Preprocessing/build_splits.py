"""
build_splits.py - builds the team's split files from the extracted ManyTx_rx18-2.pkl.

Usage:
  python3 build_splits.py ManyTx_rx18-2.pkl                       # seeds 0 1 2, 100 known devices
  python3 build_splits.py ManyTx_rx18-2.pkl --chipset-csv tx_chipset.csv   # stratified, if you find a table
Options: --seeds 0 1 2 (use 0 1 2 3 4 for 5 splits) | --n-known 100 | --min-per-day 40 | --out-prefix splits

Input layout: data[tx][0][day] -> array (N, 256, 2)   (made by extract_rx_stream.py)
Output: <out-prefix>_seed{S}.npz per seed. Seed 0 is the main run; 1 and 2 are for averaging.

Keys in each .npz:
  X            float32 (N, 2, 256)  per-packet RMS-normalised, channel 0 = I, channel 1 = Q
  device       int64 (N,)   device id 0..D-1 (index into tx_names)
  day          int64 (N,)   0..3
  part         int64 (N,)   0 train | 1 early-stop | 2 same-day test (days 1-2)
                            3 threshold (day 3, half A) | 4 day-3 test (half B) | 5 day-4 test | -1 unused
  is_known     bool  (N,)
  known_label  int64 (N,)   0..K-1 for known devices (classifier target), -1 for unknown
  tx_names, known_devices, unknown_devices, seed

Rules:
  * Packet split is random inside each (device, day) cell (no order in the pickle) and is the
    SAME for every seed. Only the known/unknown device split changes with the seed.
  * Days 1-2: 70/10/20 per cell, so both days appear in train (needed for cross-day positives).
  * Unknown devices keep only their test packets (parts 2, 4, 5); their 0/1/3 packets become -1,
    so unknowns never touch training, early stopping or the threshold.
"""
import argparse, csv, pickle
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("path")
ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
ap.add_argument("--n-known", type=int, default=100)
ap.add_argument("--min-per-day", type=int, default=40)
ap.add_argument("--packet-seed", type=int, default=0)
ap.add_argument("--chipset-csv", default=None, help="CSV with columns tx,chipset (optional)")
ap.add_argument("--out-prefix", default="splits")
a = ap.parse_args()

PART_NAMES = {0: "train", 1: "early-stop", 2: "same-day test", 3: "threshold",
              4: "day-3 test", 5: "day-4 test", -1: "unused"}

# ---------- load and filter devices ----------
with open(a.path, "rb") as f:
    D = pickle.load(f)
data, tx_list = D["data"], [str(t) for t in D["tx_list"]]
n_days = len(D["capture_date_list"])
assert n_days == 4, f"expected 4 days, got {n_days}"

N_DUP = 0
def cell(t, d, count=False):
    """Packets of transmitter t on day d, with exact duplicate packets removed (first copy kept), so a
    duplicate can never sit in both train and test (the KDD Cup 99 leak, Lecture 12)."""
    global N_DUP
    x = data[t][0][d]
    if x is None or len(x) == 0:
        return np.zeros((0, 256, 2), np.float32)
    x = np.asarray(x, np.float32)
    _, first = np.unique(x.reshape(len(x), -1), axis=0, return_index=True)
    if count:
        N_DUP += len(x) - len(first)
    return x[np.sort(first)]

counts = np.array([[len(cell(t, d, count=True)) for d in range(n_days)] for t in range(len(tx_list))])
print(f"exact duplicate packets removed (within transmitter-day): {N_DUP}")
keep = np.where(counts.min(1) >= a.min_per_day)[0]
n_dev = len(keep)
print(f"devices: {len(tx_list)} total, {n_dev} with >= {a.min_per_day} packets on every day")
assert a.n_known < n_dev, "--n-known must be smaller than the number of kept devices"
tx_names = np.array([tx_list[t] for t in keep])

# ---------- per-packet RMS normalisation + packet-level split ----------
def rms_norm(x):  # (n, 256, 2) -> (n, 2, 256)
    p = np.sqrt(np.mean(np.sum(x.astype(np.float64) ** 2, axis=2), axis=1))  # (n,)
    x = x / np.maximum(p, 1e-12)[:, None, None]
    return np.ascontiguousarray(x.transpose(0, 2, 1)).astype(np.float32)

rng = np.random.default_rng(a.packet_seed)
Xs, dev, day, part = [], [], [], []
for i, t in enumerate(keep):
    for d in range(n_days):
        x = cell(t, d)
        n = len(x)
        perm = rng.permutation(n)
        p = np.empty(n, np.int64)
        if d < 2:                                   # days 1-2: 70 / 10 / 20
            n_tr = int(round(0.7 * n))
            n_es = max(1, int(round(0.1 * n)))
            p[perm[:n_tr]] = 0
            p[perm[n_tr:n_tr + n_es]] = 1
            p[perm[n_tr + n_es:]] = 2
        elif d == 2:                                # day 3: half threshold, half test
            h = n // 2
            p[perm[:h]] = 3
            p[perm[h:]] = 4
        else:                                       # day 4: all cross-day test
            p[:] = 5
        Xs.append(rms_norm(x))
        dev.append(np.full(n, i, np.int64))
        day.append(np.full(n, d, np.int64))
        part.append(p)
X = np.concatenate(Xs)
dev, day, part = np.concatenate(dev), np.concatenate(day), np.concatenate(part)
del Xs
# duplicates ACROSS transmitters/days (would leak between devices or days)
_, inv, cnt = np.unique(X.reshape(len(X), -1), axis=0, return_inverse=True, return_counts=True)
print(f"identical packets shared between different transmitter-days: {int((cnt[inv.ravel()] > 1).sum())} (should be 0)")
print(f"packets: {len(X)}  X shape {X.shape}  ({X.nbytes / 1e6:.0f} MB)")
print(f"RMS check (should be 1.0): {np.sqrt((X.astype(np.float64) ** 2).sum(1).mean(1)).mean():.4f}")

# ---------- device split (stratified if a chipset table is given) ----------
groups = None
if a.chipset_csv:
    with open(a.chipset_csv) as f:
        table = {r["tx"].strip(): r["chipset"].strip() for r in csv.DictReader(f)}
    g = np.array([table.get(n, "missing") for n in tx_names], dtype=object)
    vals, cnt = np.unique(g, return_counts=True)
    rare = set(vals[cnt < 3])
    g = np.array(["other" if v in rare else v for v in g], dtype=object)
    vals, cnt = np.unique(g, return_counts=True)
    if "other" in vals and cnt[list(vals).index("other")] < 2:   # sklearn needs >= 2 per group
        g[g == "other"] = vals[np.argmax(cnt)]
    groups = g
    print("chipset groups:", {k: int(v) for k, v in zip(*np.unique(groups, return_counts=True))})
else:
    print("no chipset table: random known/unknown split per seed (state as a limitation)")

def split_devices(seed):
    ids = np.arange(n_dev)
    if groups is None:
        perm = np.random.default_rng(seed).permutation(n_dev)
        return np.sort(perm[:a.n_known]), np.sort(perm[a.n_known:])
    from sklearn.model_selection import train_test_split
    k, u = train_test_split(ids, train_size=a.n_known, stratify=groups, random_state=seed)
    return np.sort(k), np.sort(u)

# ---------- write one file per seed ----------
for seed in a.seeds:
    known, unknown = split_devices(seed)
    is_known_dev = np.zeros(n_dev, bool)
    is_known_dev[known] = True
    is_known = is_known_dev[dev]
    part_s = part.copy()
    part_s[~is_known & np.isin(part, [0, 1, 3])] = -1
    lab = -np.ones(n_dev, np.int64)
    lab[known] = np.arange(len(known))
    known_label = lab[dev]

    # sanity checks
    assert not set(known) & set(unknown)
    assert is_known[np.isin(part_s, [0, 1, 3])].all(), "unknown packet leaked into train/es/threshold"
    for p in range(6):
        have = np.unique(dev[(part_s == p) & is_known])
        assert len(have) == len(known), f"some known device has no packets in part {p}"
    tr = (part_s == 0)
    days_per_dev = [len(np.unique(day[tr & (dev == k)])) for k in known]
    assert min(days_per_dev) == 2, "a known device is missing a day in train (cross-day positives)"

    out = f"{a.out_prefix}_seed{seed}.npz"
    np.savez(out, X=X, device=dev, day=day, part=part_s, is_known=is_known,
             known_label=known_label, tx_names=tx_names,
             known_devices=known, unknown_devices=unknown, seed=np.int64(seed))
    if groups is not None:
        kg = {k: int(v) for k, v in zip(*np.unique(groups[known], return_counts=True))}
        ug = {k: int(v) for k, v in zip(*np.unique(groups[unknown], return_counts=True))}
        print(f"  chipsets known={kg} unknown={ug}")
    print(f"\nsaved {out}: {len(known)} known, {len(unknown)} unknown devices")
    print(f"  {'part':<16}{'known':>8}{'unknown':>9}")
    for p in [0, 1, 2, 3, 4, 5, -1]:
        m = part_s == p
        print(f"  {p:>2} {PART_NAMES[p]:<13}{(m & is_known).sum():>8}{(m & ~is_known).sum():>9}")
