"""common.py - shared model, data and scoring code. Imported by train.py, evaluate.py and the demo."""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

PART = {"train": 0, "early_stop": 1, "same_day": 2, "threshold": 3, "day3": 4, "day4": 5}
TEST_PARTS = {"same_day": 2, "day3": 4, "day4": 5}
# Part 3 (day 3, half A, known devices only) is the validation set of an UNSEEN day.
# It is used to pick the best epoch (train.py --select day3) and to set the threshold.
# Day 4 (part 5) is never touched until the final evaluation.


def set_seed(s):
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


def load_split(path):
    S = np.load(path, allow_pickle=False)
    return {k: S[k] for k in S.files}


# ---------------- model ----------------
class Backbone(nn.Module):
    """(B, 2, 256) -> (B, 128). 5 blocks of Conv1d -> BatchNorm -> ReLU -> MaxPool, then global avg pool."""
    def __init__(self, chans=(32, 64, 128, 128, 128), k=7):
        super().__init__()
        layers, c_in = [], 2
        for c in chans:
            layers += [nn.Conv1d(c_in, c, k, padding=k // 2, bias=False),
                       nn.BatchNorm1d(c), nn.ReLU(inplace=True), nn.MaxPool1d(2)]
            c_in = c
        self.features = nn.Sequential(*layers)
        self.out_dim = c_in

    def forward(self, x):
        return self.features(x).mean(-1)          # global average pooling over time


class EmbedNet(nn.Module):
    """Metric-learning model: 64-d L2-normalised embedding."""
    def __init__(self, dim=64):
        super().__init__()
        self.backbone = Backbone()
        self.head = nn.Linear(self.backbone.out_dim, dim)

    def forward(self, x):
        return F.normalize(self.head(self.backbone(x)), dim=1)


class SoftmaxNet(nn.Module):
    """Baseline closed-set classifier: same backbone, Linear to K known devices (logits)."""
    def __init__(self, n_classes):
        super().__init__()
        self.backbone = Backbone()
        self.head = nn.Linear(self.backbone.out_dim, n_classes)

    def forward(self, x):
        return self.head(self.backbone(x))

    def features(self, x):
        """Baseline 2: L2-normalised 128-d backbone features (scored with prototypes + distance)."""
        return F.normalize(self.backbone(x), dim=1)


class FeatureView(nn.Module):
    """Wraps a SoftmaxNet so forward() returns its normalised backbone features (for forward_all)."""
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        return self.net.features(x)


def build_model(kind, n_classes=None):
    return EmbedNet() if kind == "embed" else SoftmaxNet(n_classes)


def n_params(m):
    return sum(p.numel() for p in m.parameters())


# ---------------- augmentation ----------------
def random_phase_rotation(x):
    """Rotate each packet's I/Q by a random carrier phase (channel effect, not a device feature)."""
    th = torch.rand(x.shape[0], 1, device=x.device) * 2 * np.pi
    c, s = torch.cos(th), torch.sin(th)
    i, q = x[:, 0], x[:, 1]
    return torch.stack([i * c - q * s, i * s + q * c], 1)


# ---------------- loss ----------------
def _masks(y, day, cross_day):
    same = y[:, None] == y[None, :]
    eye = torch.eye(len(y), dtype=torch.bool, device=y.device)
    pos = same & ~eye
    if cross_day:                      # positive partner must come from the other day
        pos &= day[:, None] != day[None, :]
    return same, eye, pos


def batch_hard_triplet(emb, y, day, margin=0.2, cross_day=True, soft=False):
    """For each anchor: farthest positive (same device; other day if cross_day) and
    closest negative (other device). Hinge (or softplus if soft) on their difference."""
    d = torch.cdist(emb, emb)
    same, eye, pos = _masks(y, day, cross_day)
    hardest_pos = d.masked_fill(~pos, -1.0).max(1).values
    hardest_neg = d.masked_fill(same, 1e9).min(1).values
    valid = pos.any(1)
    gap = hardest_pos - hardest_neg
    l = F.softplus(gap) if soft else F.relu(gap + margin)
    return l[valid].mean()


def supcon(emb, y, day, temperature=0.1, cross_day=True):
    """Supervised contrastive loss (Khosla et al. 2020). Positives: same device (other day if cross_day).
    Denominator: all other-device packets plus the positives; same-device same-day pairs are ignored."""
    sim = emb @ emb.T / temperature
    same, eye, pos = _masks(y, day, cross_day)
    keep = ~same | pos                              # negatives + positives
    sim = sim.masked_fill(~keep, -1e9)
    log_prob = sim - torch.logsumexp(sim, dim=1, keepdim=True)
    n_pos = pos.sum(1)
    valid = n_pos > 0
    loss = -(log_prob * pos).sum(1)[valid] / n_pos[valid]
    return loss.mean()


# ---------------- inference helpers ----------------
@torch.no_grad()
def forward_all(model, X, device, bs=1024):
    model.eval()
    out = []
    for i in range(0, len(X), bs):
        out.append(model(torch.from_numpy(X[i:i + bs]).to(device)).float().cpu())
    return torch.cat(out).numpy()


def prototypes(emb, dev, known_devices):
    """One L2-normalised mean embedding per known device, rows ordered like known_devices."""
    P = np.stack([emb[dev == k].mean(0) for k in known_devices])
    return P / np.linalg.norm(P, axis=1, keepdims=True)


def embed_scores(emb, P, known_devices):
    """score = distance to nearest prototype (higher = more likely unknown); pred = that device id."""
    d2 = (emb ** 2).sum(1, keepdims=True) + (P ** 2).sum(1)[None] - 2 * emb @ P.T
    d = np.sqrt(np.maximum(d2, 0))
    j = d.argmin(1)
    return d[np.arange(len(d)), j], known_devices[j]


def softmax_scores(logits, known_devices):
    """score = 1 - max softmax probability; pred = argmax device id."""
    z = logits - logits.max(1, keepdims=True)
    p = np.exp(z)
    p /= p.sum(1, keepdims=True)
    return 1.0 - p.max(1), known_devices[p.argmax(1)]
