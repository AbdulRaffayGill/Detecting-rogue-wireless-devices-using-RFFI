#!/usr/bin/env bash
# Trains + evaluates every variant on seeds 0 1 2, then summarises and draws the slide figures.
#
#   bash run_all.sh                    # 30 epochs, splits_seed*.npz -> runs/, results/, figures/
#   bash run_all.sh 30 splits_eq       # equalised-signal ablation: splits_eq_seed*.npz -> runs_eq/, results_eq/, figures_eq/
#   ONLY="embed softmax" bash run_all.sh   # just some variants
#   FORCE=1 bash run_all.sh            # retrain/re-evaluate even if outputs exist
#
# Finished runs are skipped, so after a Colab disconnect just run the same command again.
set -e
EPOCHS=${1:-30}
PREFIX=${2:-splits}
SUF=${PREFIX#splits}                     # "" or "_eq"
RUNS=runs$SUF; RES=results$SUF; FIG=figures$SUF
# seeds = every ${PREFIX}_seed<S>.npz found (build 5 with: python3 build_splits.py <pkl> --seeds 0 1 2 3 4)
SEEDS=${SEEDS:-$(ls ${PREFIX}_seed*.npz 2>/dev/null | sed -E "s/.*_seed([0-9]+)\.npz/\1/" | sort -n | tr '\n' ' ')}
[ -n "$SEEDS" ] || { echo "no ${PREFIX}_seed*.npz found"; exit 1; }
echo "splits: $SEEDS"

# name | train.py flags                       (main method first, then baselines, then ablations)
VARIANTS=(
  "embed|--model embed"
  "softmax|--model softmax"
  "embed_aug|--model embed --aug"
  "softmax_aug|--model softmax --aug"
  "embed_es|--model embed --select es"
  "embed_nocross|--model embed --no-cross-day"
  "embed_triplet|--model embed --loss triplet"
)

for S in $SEEDS; do
  SPLIT=${PREFIX}_seed$S.npz
  [ -f "$SPLIT" ] || { echo "missing $SPLIT"; exit 1; }
  for V in "${VARIANTS[@]}"; do
    NAME=${V%%|*}; FLAGS=${V#*|}
    if [ -n "$ONLY" ] && [[ " $ONLY " != *" $NAME "* ]]; then continue; fi
    OUT=$RUNS/${NAME}_seed$S
    echo "=================== $NAME seed $S"
    if [ -n "$FORCE" ] || [ ! -f "$OUT/train_info.json" ]; then
      python3 train.py --split "$SPLIT" --out "$OUT" --epochs "$EPOCHS" --seed "$S" $FLAGS
    else
      echo "(trained already, skipping)"
    fi
    if [ -n "$FORCE" ] || [ ! -f "$RES/metrics_${NAME}_seed$S.json" ]; then
      python3 evaluate.py --split "$SPLIT" --ckpt "$OUT/best.pt" --out "$RES"
    fi
    # softmax checkpoints are also scored as baseline 2 (prototypes on backbone features)
    if [[ $NAME == softmax* ]] && { [ -n "$FORCE" ] || [ ! -f "$RES/metrics_${NAME}_proto_seed$S.json" ]; }; then
      python3 evaluate.py --split "$SPLIT" --ckpt "$OUT/best.pt" --out "$RES" --score proto
    fi
  done
done

python3 summarize.py --dir "$RES"
python3 make_figures.py --results "$RES" --runs "$RUNS" --out "$FIG"
