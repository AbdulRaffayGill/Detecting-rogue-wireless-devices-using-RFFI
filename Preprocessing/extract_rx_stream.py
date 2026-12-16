"""
extract_rx_stream.py - low-memory extractor for WiSig ManyTx.pkl.
Layout: data[tx][rx][day][eq] -> array (N, 256, 2) float64; equalized_list = [0, 1] (0 = raw).
Keeps ONLY one receiver and one equalisation setting (raw by default), as float32.
Output: {"tx_list", "rx_list": [rx], "capture_date_list", "data": data[tx][0][day] -> array}
Usage: python3 extract_rx_stream.py ManyTx.pkl --rx 18-2 --out ManyTx_rx18-2.pkl
       python3 extract_rx_stream.py ManyTx.pkl --rx 18-2 --eq 1 --out ManyTx_rx18-2_eq.pkl   # equalised ablation
"""
import pickle, argparse
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("path")
ap.add_argument("--rx", default="18-2")
ap.add_argument("--out", default="ManyTx_rx18-2.pkl")
ap.add_argument("--eq", type=int, default=0, help="0 = raw signals (main), 1 = WiSig equalised signals (ablation)")
a = ap.parse_args()

class Keeper:
    counter = 0
    keep = staticmethod(lambda i: False)
    def __init__(self, *args):
        self.arr = None
    def __setstate__(self, state):
        i = Keeper.counter
        Keeper.counter += 1
        self.i = i
        _, shape, dtype, fortran, raw = state
        if Keeper.keep(i):
            x = np.ndarray(shape, dtype=dtype, buffer=raw, order="F" if fortran else "C")
            self.arr = x.astype(np.float32)

def _reconstruct(subtype, shape, dtype):
    return Keeper()

class U(pickle.Unpickler):
    def find_class(self, module, name):
        if name == "_reconstruct" and "multiarray" in module:
            return _reconstruct
        if name == "ndarray" and "numpy" in module:
            return object
        return super().find_class(module, name)

def load(keep):
    Keeper.counter = 0
    Keeper.keep = staticmethod(keep)
    with open(a.path, "rb") as f:
        return U(f).load()

# pass 1: drop every array, learn the structure
D = load(lambda i: False)
tx_list, rx_list = list(D["tx_list"]), list(D["rx_list"])
dates = list(D["capture_date_list"])
eq_list = list(D["equalized_list"])
n_tx, n_rx, n_days, n_eq = len(tx_list), len(rx_list), len(dates), len(eq_list)
total = Keeper.counter
print(f"pass1: n_tx={n_tx} n_rx={n_rx} n_days={n_days} n_eq={n_eq} arrays={total}")
assert total == n_tx * n_rx * n_days * n_eq, "array count mismatch; send me this output"
rx_i = [i for i, r in enumerate(map(str, rx_list)) if r == a.rx][0]
eq_i = eq_list.index(a.eq)
print("receiver:", rx_list[rx_i], "| equalized =", a.eq, "-> eq index:", eq_i)

def idx(t, r, d, e):
    return ((t * n_rx + r) * n_days + d) * n_eq + e

wanted = {idx(t, rx_i, d, eq_i) for t in range(n_tx) for d in range(n_days)}

# pass 2: keep only wanted arrays
D = load(lambda i: i in wanted)
flat = []
def walk(o):
    if isinstance(o, Keeper):
        flat.append(o)
    elif isinstance(o, (list, tuple)):
        for e in o:
            walk(e)
walk(D["data"])
flat.sort(key=lambda k: k.i)
assert len(flat) == total

small = [[[flat[idx(t, rx_i, d, eq_i)].arr for d in range(n_days)]] for t in range(n_tx)]
out = {"tx_list": tx_list, "rx_list": [rx_list[rx_i]], "capture_date_list": dates,
       "max_sig": D.get("max_sig"), "data": small}
with open(a.out, "wb") as f:
    pickle.dump(out, f, protocol=4)
print("saved", a.out)
