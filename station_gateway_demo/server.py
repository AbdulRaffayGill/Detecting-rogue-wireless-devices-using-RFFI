"""
server.py - backend of the "Station Gateway" RFFI demo game.

Loads OUR trained model and OUR real WiSig split (no dummy data), and runs the model live on every
packet the player sends. Start it, then open http://localhost:8000 in a browser.

  python3 server.py --base /path/to/wisig            # final model: embed_aug, split 0
  python3 server.py --base /path/to/wisig --seed 1   # same variant, split 1 (its own known/unknown devices)

Needs in --base (all produced by our Colab run):
  common.py                                   model definition and scoring code
  splits_seed<S>.npz                          the real WiSig packets and the known/unknown split
  runs/<variant>_seed<S>/best.pt              the trained model
  results/deploy_<variant>_seed<S>.npz        its prototypes and day-3 threshold
  results/metrics_<variant>_seed<S>.json      (optional) its reported metrics, shown in the app
"""
import argparse, json, os, sys, time
import numpy as np
import torch
from flask import Flask, jsonify, request, send_from_directory

ap = argparse.ArgumentParser()
ap.add_argument("--base", default=".", help="folder with common.py, splits, runs/ and results/")
ap.add_argument("--seed", type=int, default=0, help="which split/model pair to load (0-4)")
ap.add_argument("--variant", default="embed_aug", help="model variant (an embed* variant)")
ap.add_argument("--port", type=int, default=8000)
a = ap.parse_args()

BASE = os.path.abspath(a.base)
sys.path.insert(0, BASE)
from common import load_split, build_model, forward_all, embed_scores   # our own project code

SPLIT = f"{BASE}/splits_seed{a.seed}.npz"
CKPT = f"{BASE}/runs/{a.variant}_seed{a.seed}/best.pt"
DEPLOY = f"{BASE}/results/deploy_{a.variant}_seed{a.seed}.npz"
METRICS = f"{BASE}/results/metrics_{a.variant}_seed{a.seed}.json"
for p in (SPLIT, CKPT, DEPLOY):
    if not os.path.exists(p):
        sys.exit(f"missing {p}\nCopy it from Google Drive (MyDrive/wisig) into --base, keeping the same folders.")

t0 = time.time()
S = load_split(SPLIT)
X, DEV, PART, KNOWN = S["X"], S["device"], S["part"], S["is_known"]
NAMES = [str(n) for n in S["tx_names"]]
ck = torch.load(CKPT, map_location="cpu", weights_only=False)
if ck["kind"] != "embed":
    sys.exit(f"{a.variant} is a '{ck['kind']}' model; this app scores embedding models (embed*)")
MODEL = build_model(ck["kind"], ck["n_classes"])
MODEL.load_state_dict(ck["model"]); MODEL.eval()
Dp = np.load(DEPLOY, allow_pickle=True)
P, KNOWN_DEV, THR_DAY3 = Dp["prototypes"], Dp["known_devices"], float(Dp["threshold"])
assert np.array_equal(KNOWN_DEV, S["known_devices"]), "deploy file and split file come from different splits"
N_PARAMS = sum(p.numel() for p in MODEL.parameters())

# Test parts only: the model never trained on these, and no decision was made with them.
TESTS = {"same_day": [2], "day3": [4], "day4": [5]}
TEST_NAME = {2: "Same day (days 1-2, held-out test)", 4: "Day 3 (half B, test)", 5: "Day 4 (new day, test)"}

# Second threshold: 95th percentile of known scores on the held-out early-stop packets (part 1, days 1-2,
# known devices only, never trained on). Calibrated for the training days; shown as an option in the app.
dev_t = torch.device("cpu")
es = np.where(PART == 1)[0]
s_es, _ = embed_scores(forward_all(MODEL, X[es], dev_t), P, KNOWN_DEV)
THR_TRAIN = float(np.percentile(s_es, 95))
THRESHOLDS = {"day3": THR_DAY3, "train": THR_TRAIN}

# Whole-test-set summary at both thresholds (same computation as evaluate.py), for the "about" panel.
test_idx = np.where(np.isin(PART, [2, 4, 5]))[0]
s_all, p_all = embed_scores(forward_all(MODEL, X[test_idx], dev_t), P, KNOWN_DEV)
SUMMARY = {}
for tname, parts in TESTS.items():
    m = np.isin(PART[test_idx], parts)
    kn, d = KNOWN[test_idx][m], DEV[test_idx][m]
    s, pr = s_all[m], p_all[m]
    from sklearn.metrics import roc_auc_score
    row = {"auroc": float(roc_auc_score(~kn, s)), "n_known": int(kn.sum()), "n_unknown": int((~kn).sum())}
    for mode, thr in THRESHOLDS.items():
        acc = kn & (s < thr)
        row[mode] = {"known_accepted": float((s[kn] < thr).mean()),
                     "unknown_rejected": float((s[~kn] >= thr).mean()),
                     "correct_name_when_accepted": float((pr[acc] == d[acc]).mean()) if acc.any() else None}
    SUMMARY[tname] = row
REPORTED = json.load(open(METRICS)) if os.path.exists(METRICS) else None

DEVICES = []
for i, name in enumerate(NAMES):
    known = bool(np.isin(i, KNOWN_DEV))
    DEVICES.append({"id": i, "name": name, "role": "trusted" if known else "intruder",
                    "packets": {t: int(((DEV == i) & np.isin(PART, ps)).sum()) for t, ps in TESTS.items()}})
print(f"loaded {a.variant} split {a.seed}: {len(NAMES)} devices ({len(KNOWN_DEV)} trusted), "
      f"{len(X)} packets, thresholds day3={THR_DAY3:.4f} train={THR_TRAIN:.4f} ({time.time() - t0:.1f}s)")

def clean(o):
    """Replace NaN/inf with None so browsers can parse the JSON."""
    if isinstance(o, float):
        return o if np.isfinite(o) else None
    if isinstance(o, dict):
        return {k: clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    return o


rng = np.random.default_rng()
app = Flask(__name__, static_folder=None)
HERE = os.path.dirname(os.path.abspath(__file__))


@app.get("/")
def index():
    return send_from_directory(HERE, "index.html")


@app.get("/api/info")
def info():
    return jsonify(clean({"variant": a.variant, "seed": a.seed, "params": N_PARAMS, "epoch": ck["epoch"],
                    "thresholds": THRESHOLDS, "devices": DEVICES, "summary": SUMMARY,
                    "reported": {k: REPORTED[k] for k in ("same_day", "day3", "day4")} if REPORTED else None,
                    "files": {"split": os.path.basename(SPLIT), "model": os.path.relpath(CKPT, BASE),
                              "deploy": os.path.relpath(DEPLOY, BASE)}}))


@app.post("/api/send")
def send():
    q = request.get_json(force=True) or {}
    test = q.get("test", "day4")
    parts = TESTS.get(test, [2, 4, 5]) if test != "any" else [2, 4, 5]
    thr_mode = q.get("threshold", "day3")
    thr = THRESHOLDS.get(thr_mode, THR_DAY3)

    if q.get("device_id") is not None:
        dev = int(q["device_id"])
    else:
        role = q.get("role", "any")
        pool = [d["id"] for d in DEVICES if role == "any" or d["role"] == role]
        dev = int(rng.choice(pool))
    cand = np.where((DEV == dev) & np.isin(PART, parts))[0]
    if len(cand) == 0:
        return jsonify({"error": f"{NAMES[dev]} has no test packets for that day"}), 400
    i = int(rng.choice(cand))

    # ---- the real model, on the real packet ----
    t = time.perf_counter()
    with torch.no_grad():
        emb = MODEL(torch.from_numpy(X[i:i + 1])).numpy()
    d = np.linalg.norm(P - emb, axis=1)                  # distance to every trusted device's prototype
    ms = (time.perf_counter() - t) * 1000
    order = np.argsort(d)
    score, nearest = float(d[order[0]]), int(KNOWN_DEV[order[0]])
    accepted = score < thr
    truth_known = bool(KNOWN[i])
    if truth_known:
        outcome = ("correct" if nearest == dev else "misnamed") if accepted else "blocked"
    else:
        outcome = "slipped" if accepted else "caught"

    return jsonify(clean({
        "packet_index": i, "test": TEST_NAME[int(PART[i])], "device_id": dev, "device": NAMES[dev],
        "truth": "trusted" if truth_known else "intruder",
        "iq": np.round(X[i], 3).tolist(),
        "score": score, "threshold": thr, "threshold_mode": thr_mode,
        "decision": "accept" if accepted else "reject",
        "nearest": NAMES[nearest], "nearest_id": nearest,
        "top3": [{"name": NAMES[int(KNOWN_DEV[j])], "distance": float(d[j])} for j in order[:3]],
        "outcome": outcome, "inference_ms": ms,
    }))


if __name__ == "__main__":
    print(f"open http://localhost:{a.port} in your browser (Ctrl+C to stop)")
    app.run(host="127.0.0.1", port=a.port, debug=False)
