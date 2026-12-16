# Station Gateway: RFFI demo game

A game-style demo of our open-set RF fingerprinting model. Every packet is a real WiSig test packet from
our split, and every decision is made live by our trained model (`embed_aug`, split 0). Nothing is simulated.

## 1. Put these files in one folder (your project folder, e.g. `wisig/`)
Download them from Google Drive `MyDrive/wisig/`, keeping the same sub-folders:
```
wisig/
  common.py
  splits_seed0.npz
  runs/embed_aug_seed0/best.pt
  results/deploy_embed_aug_seed0.npz
  results/metrics_embed_aug_seed0.json      (optional: reported numbers)
```
`splits_seed0.npz` is already on your laptop (you built it there); you only need to download the other files.

## 2. Install (once)
```
pip install -r requirements.txt
```

## 3. Start
```
python3 server.py --base /path/to/wisig          (Linux / Mac)
python server.py --base C:\path\to\wisig         (Windows)
```
Wait for "open http://localhost:8000", then open that address in a browser. Works offline.
Stop with Ctrl+C. Another split: add `--seed 1` (needs that split's files).

## How it works
- `server.py` loads the model, the split file and the prototypes/threshold, then waits for requests.
- "Send" picks a random real packet of the chosen device from a **test** part of the split only
  (same-day test, day-3 half B or day 4), never from training or validation packets.
- The model turns the packet into a 64-number fingerprint, measures its distance to all 100 crew prototypes,
  and accepts it as the nearest crew member if the distance is below the limit; otherwise it blocks it.
- The page shows the real signal (I and Q), the distance against the limit, the decision, the truth,
  the 3 nearest crew members and the packet number in the split file.

## The two limits
- **Day-3 limit (used in our report):** 95th percentile of known-device distances on day 3 half A.
- **Training-days limit:** 95th percentile of known-device distances on the held-out early-stop packets
  (days 1-2, never trained on). It suits same-day packets. This is a demo option and is not part of the report.

## What to expect (honest)
With the day-3 limit on day 4, most impostors get in. That is our real result (about 0.65 AUROC on a new day).
To show the model working well, choose "Same days as training" and the "Training-days limit".
The "About" panel shows the same whole-test-set numbers as our report.
