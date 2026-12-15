# Open-Set RF Fingerprinting on WiSig (Rogue Device Detection)

Identify known Wi-Fi transmitters from raw I/Q samples and **reject unknown (rogue) ones**, evaluated on a
recording day the model never saw. Built on the [WiSig](https://cores.ee.columbia.edu/wisig/) **ManyTx**
dataset (receiver `18-2`, 4 capture days).
## Idea

1. **Enrol** 100 known devices: one prototype (mean embedding) per device.
2. **Score** each incoming packet by its distance to the nearest prototype.
3. **Decide:** below the threshold → accept and name the device; above it → reject as unknown.

The threshold is the 95th percentile of known-device scores on a held-out day (day 3, half A), so about 5% of
known packets are rejected by design.

## Models

We use one small 1D CNN (about 310k parameters) that reads the raw I/Q samples of a Wi-Fi packet. We trained it in three ways:

Name: Ours (embed)
How it's trained: The CNN outputs a 64-number fingerprint, trained so
  packets from the same device (taken on different days) end up close
  together and different devices end up far apart
How it flags an unknown device: Distance to the nearest known device's
  fingerprint
────────────────────────────────────────
Name: Baseline 1 (softmax)
How it's trained: The CNN is trained as a normal classifier over the 100
  known devices
How it flags an unknown device: Low confidence in its best guess

Variations we tested
- Adding random phase rotation to the training data (*_aug).
- Choosing the best training epoch on days 1–2 instead of on an unseen day (embed_es).
- Allowing same-day pairs as positives (embed_nocross).
- A triplet loss (embed_triplet), which collapsed during training. That is why we switched to the contrastive loss.

## Data splits

* 141 devices with ≥ 40 packets per day → 100 known / 41 unknown (random per seed, 5 seeds).
* Known devices: days 1–2 → 70% train / 10% early-stop / 20% same-day test; day 3 half A → validation
  (model selection + threshold), half B → test; day 4 → test.
* Unknown devices only appear in test sets. Nothing is fitted on test data.
* **Day 4 is the headline result**; same-day numbers are optimistic (packets are split randomly within a day).

## Results (mean ± std over 5 splits, unknown = positive class)

| Variant | Same-day AUROC | Day-3 AUROC | **Day-4 AUROC** |
|---|---|---|---|
| Ours (`embed`) | 0.909 ± 0.003 | 0.675 ± 0.019 | 0.653 ± 0.013 |
| **Ours + phase aug (`embed_aug`, final)** | **0.946 ± 0.003** | 0.698 ± 0.035 | 0.664 ± 0.021 |
| Baseline 1 (softmax) | 0.884 ± 0.016 | 0.692 ± 0.017 | 0.655 ± 0.033 |
| Baseline 2 (softmax + prototypes) | 0.918 ± 0.007 | 0.703 ± 0.010 | 0.683 ± 0.015 |
| Ours with triplet loss | 0.845 ± 0.018 | 0.639 ± 0.027 | 0.601 ± 0.033 |

**Takeaways (honest version):** open-set detection works well within a day but **degrades sharply on a new day**
(AUROC ≈ 0.95 → 0.66). On day 4 the embedding method is on par with the baselines rather than clearly better, and at
the 5%-FRR threshold only ~11% of rogue packets are rejected. For the final model, ~39% of known devices are almost never
recognised on day 4 (accuracy < 10%) while ~35% are recognised reliably (> 80%), so failures are concentrated in specific devices.
Aggregating over 5–10 packets helps only slightly (day-4 AUROC ≈ 0.69). Full numbers: `results_v2/results/summary*.csv`
and `results_v2/figures/analysis.txt`.

## Repository layout

| File | Purpose |
|---|---|
| `extract_rx_stream.py` | Low-RAM extraction of one receiver (raw or equalised) from `ManyTx.pkl` |
| `verify_wisig.py` | Sanity-checks data assumptions, writes `tx_day_counts.csv` |
| `build_splits.py` | Device filtering, RMS normalisation, known/unknown + day splits → `splits_seed*.npz` |
| `common.py` | Backbone, models, SupCon/triplet losses, phase augmentation, scoring helpers |
| `train.py` | Trains one variant on one split (checkpoint, resume, `history.csv`) |
| `evaluate.py` | Threshold, metrics, ROC/histograms, per-device and confusion tables |
| `summarize.py` / `make_figures.py` | Mean ± std tables; figures `fig1–7` and `analysis.txt` |
| `run_all.sh` | Runs every variant on every split, then summarises |
| `run_colab.ipynb` / `demo.ipynb` | Colab GPU runner / interactive accept-or-reject demo |
| `results_v2/` | Saved metrics, figures and training histories (also zipped as `results_v2.zip`) |
| `RF_Fingerprinting_Project_Documentation.docx` | Full project write-up |
| `README_detailed.md` | Longer notes: course-methodology mapping, metric definitions, disclosure |

## Quick start

```bash
pip install -r requirements.txt

# 1. Get ManyTx.pkl from the WiSig site (not included here), then, once:
python3 extract_rx_stream.py ManyTx.pkl --rx 18-2 --out ManyTx_rx18-2.pkl
python3 verify_wisig.py ManyTx_rx18-2.pkl
python3 build_splits.py ManyTx_rx18-2.pkl --seeds 0 1 2 3 4      # or use the provided splits_seed*.npz

# 2. Train + evaluate all variants (GPU recommended; ~15–20 min for 3 splits on Colab T4)
bash run_all.sh                       # ONLY="embed softmax" for a subset, FORCE=1 to redo, finished runs are skipped

# 3. Single run
python3 train.py    --split splits_seed0.npz --model embed --aug --out runs/embed_aug_seed0 --seed 0
python3 evaluate.py --split splits_seed0.npz --ckpt runs/embed_aug_seed0/best.pt --out results
```

`run_all.sh` writes to `runs/`, `results/` and `figures/`; the committed copies live under `results_v2/`.
For the demo, run `demo.ipynb` after producing `runs/embed_seed0/best.pt` and `results/deploy_embed_seed0.npz`.

## Metrics

AUROC, EER, unknowns rejected at 5% known rejected, knowns accepted at 5% unknowns accepted, FRR/FAR at the
threshold, rogue precision/recall, accuracy / macro-F1 on accepted known packets, open-set accuracy, per-device
tables, multi-packet (k = 5, 10) decisions, parameter count and timing.

## Limitations

* Single receiver (18-2) and only 4 capture days; no claims for other receivers.
* No chipset stratification of the known/unknown split.
* ~50 packets per device per day (70 training packets per device).
* The first pipeline version was looked at on day 4 before later changes (day-3 model selection, phase
  augmentation, baseline 2, multi-packet decisions). Those changes were not tuned on day-4 numbers, but day 4 is
  not a perfectly untouched test set. All variants are reported, including those that do not help.

## Notes for publishing

`splits_seed*.npz` are ~59 MB each (~290 MB total) and `results_v2/` has ~320 files; consider Git LFS or
hosting the splits elsewhere (they can be regenerated with `build_splits.py`), and add
`*.pkl`, `runs/*/*.pt` and `*.npz` to `.gitignore`. No license file is included yet.
