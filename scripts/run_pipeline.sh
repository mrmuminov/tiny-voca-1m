#!/usr/bin/env bash
# Tiny-Voca-UZ: dataset -> features -> alignment -> training -> evaluation -> ONNX.
#
#   scripts/run_pipeline.sh all            # every step in order
#   scripts/run_pipeline.sh train          # one step (each step can be re-run; finished work is skipped)
#   scripts/run_pipeline.sh smoke          # a few clips end to end (minutes, CPU is fine)
#
# Steps: download splits inspect coverage prepare annotate train evaluate export
#
# Settings (environment variables):
#   DATA=data            where the dataset, features, annotations and runs go
#   DEVICE=cuda          cuda or cpu
#   WORKERS=<cores>      processes for feature extraction (pyin dominates)
#   BATCH_FRAMES=9000    padded frames per batch: lower it if the GPU runs out of memory (see docs/training.md)
#   STEPS=104000         training steps;  GAN_START=8000: step at which the discriminators join
#   RUN=$DATA/runs/main  training output
#   EXTRA_TRAIN_ARGS=    passed through to train (e.g. "--no-preload --max-seconds 36000")
#   HF_HUB_DISABLE_XET=1 set this if downloads through the xet backend fail on your network
set -euo pipefail

cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"

DATASET=mrmuminov/uzbek_voice_sidon_48k
ALIGNER=facebook/wav2vec2-lv-60-espeak-cv-ft
DATA=${DATA:-data}
DEVICE=${DEVICE:-cuda}
WORKERS=${WORKERS:-$(nproc)}
BATCH_FRAMES=${BATCH_FRAMES:-9000}
STEPS=${STEPS:-104000}
GAN_START=${GAN_START:-8000}
RUN=${RUN:-$DATA/runs/main}
EXTRA_TRAIN_ARGS=${EXTRA_TRAIN_ARGS:-}
PY=${PYTHON:-python}

RAW=$DATA/raw
FEATURES=$DATA/features
ANNOTATIONS=$DATA/annotations
shards() { ls "$RAW"/data/train-*.parquet; }
say() { printf '\n==> %s\n' "$*"; }

download() {
    say "download $DATASET (pinned revision) and the aligner $ALIGNER"
    $PY - "$DATASET" "$RAW" "$DATA/revision" "$ALIGNER" <<'EOF'
import sys
from pathlib import Path
from huggingface_hub import HfApi, snapshot_download
dataset, raw, revision_file, aligner = sys.argv[1:]
revision = Path(revision_file)
pinned = Path("configs/sidon/revision")    # the revision the committed splits and pitch ranges describe
sha = (revision if revision.exists() else pinned if pinned.exists() else None)
sha = sha.read_text().strip() if sha else HfApi().dataset_info(dataset).sha
snapshot_download(dataset, repo_type="dataset", revision=sha, local_dir=raw)
revision.write_text(sha + "\n")
snapshot_download(aligner)     # annotate.py loads it from the local cache only
print("dataset revision", sha)
EOF
}

splits() {
    say "validation/test split by text, per speaker (no sentence in two splits)"
    # configs/sidon/splits.json is this script's output for the pinned revision (deterministic: hash of the text)
    [ -f "$DATA/splits.json" ] || $PY scripts/make_splits.py --inputs $(shards) --output "$DATA/splits.json"
    cmp -s "$DATA/splits.json" configs/sidon/splits.json || echo "note: splits differ from configs/sidon/splits.json"
}

inspect() {
    say "per-speaker statistics and pitch ranges"
    # configs/sidon/f0.json and docs/dataset.md come from this command (40 clips per speaker)
    [ -f "$DATA/f0.json" ] || $PY scripts/inspect_dataset.py --inputs $(shards) --f0-output "$DATA/f0.json" \
        --report "$DATA/dataset.md" --clips-per-speaker 40
}

coverage() {
    say "front-end coverage of every transcript"
    $PY scripts/frontend_coverage.py --inputs $(shards) --report "$DATA/frontend_coverage.md"
}

prepare() {
    for split in train validation test; do
        say "acoustic features: $split (48 -> 24 kHz)"
        $PY -m tiny_voca_uz.prepare --inputs $(shards) --output "$FEATURES" --split $split --resample-from 48000 \
            --splits "$DATA/splits.json" --f0-ranges "$DATA/f0.json" --workers "$WORKERS" --resume
    done
}

annotate() {
    say "phoneme durations by forced alignment"
    $PY -m tiny_voca_uz.annotate --features "$FEATURES" --output "$ANNOTATIONS" \
        --dataset-revision "$(cat "$DATA/revision")" --device "$DEVICE" --resume
    echo "look at a few alignments before training: python scripts/plot_alignments.py --help"
}

train() {
    say "training: $STEPS steps, discriminators from step $GAN_START, $BATCH_FRAMES frames per batch"
    local resume=()
    [ -f "$RUN/last.pt" ] && resume=(--resume "$RUN/last.pt")
    # shellcheck disable=SC2086
    $PY -m tiny_voca_uz.train --train "$ANNOTATIONS/train.jsonl" --validation "$ANNOTATIONS/validation.jsonl" \
        --output "$RUN" --device "$DEVICE" --steps "$STEPS" --gan-start "$GAN_START" \
        --batch-frames "$BATCH_FRAMES" "${resume[@]}" $EXTRA_TRAIN_ARGS
}

evaluate() {
    say "evaluation: Whisper WER (Uzbek) and buzz metrics against the recordings"
    $PY -m tiny_voca_uz.evaluate --checkpoint "$RUN/inference.pt" --annotations "$ANNOTATIONS" \
        --output "$RUN/eval-$(date +%Y%m%d-%H%M)" --tag "$(basename "$RUN")" --device "$DEVICE" --asr-device "$DEVICE"
}

export_onnx() {
    say "ONNX export and check against PyTorch"
    $PY -m tiny_voca_uz.export --checkpoint "$RUN/inference.pt" --output "$RUN/tiny-voca-uz.onnx"
    $PY -m tiny_voca_uz.export --checkpoint "$RUN/inference.pt" --output "$RUN/check-exact.onnx" --external-noise
    $PY scripts/check_onnx.py --checkpoint "$RUN/inference.pt" --onnx "$RUN/check-exact.onnx" \
        --release "$RUN/tiny-voca-uz.onnx" --output "$RUN/onnx-check"
}

smoke() {
    # A few clips of the first shard through every step: proves the installation, not the quality.
    local S=$DATA/smoke
    mkdir -p "$S"
    say "smoke test in $S"
    $PY - "$DATASET" "$S" <<'EOF'
import sys
from pathlib import Path
from huggingface_hub import HfApi, hf_hub_download
dataset, out = sys.argv[1], Path(sys.argv[2])
sha = HfApi().dataset_info(dataset).sha
hf_hub_download(dataset, "data/train-00000-of-00011.parquet", repo_type="dataset", revision=sha, local_dir=out)
(out / "revision").write_text(sha + "\n")
EOF
    local shard=$S/data/train-00000-of-00011.parquet
    $PY scripts/make_splits.py --inputs "$shard" --output "$S/splits.json"
    $PY scripts/inspect_dataset.py --inputs "$shard" --f0-output "$S/f0.json" --report "$S/dataset.md" --clips-per-speaker 10
    for pair in "train 48" "validation 8" "test 8"; do
        set -- $pair
        $PY -m tiny_voca_uz.prepare --inputs "$shard" --output "$S/features" --split "$1" --resample-from 48000 \
            --splits "$S/splits.json" --f0-ranges "$S/f0.json" --workers "$WORKERS" --limit "$2" --resume
    done
    $PY -c "from huggingface_hub import snapshot_download; snapshot_download('$ALIGNER')"
    $PY -m tiny_voca_uz.annotate --features "$S/features" --output "$S/annotations" \
        --dataset-revision "$(cat "$S/revision")" --device "$DEVICE" --resume
    rm -rf "$S/run"
    $PY -m tiny_voca_uz.train --train "$S/annotations/train.jsonl" --validation "$S/annotations/validation.jsonl" \
        --output "$S/run" --device "$DEVICE" --steps 60 --gan-start 40 --gan-ramp 10 --warmup 10 --subset 8 \
        --batch-frames 2000 --log-every 10 --save-every 30 --keep-every 30 --validation-size 4 \
        --teacher-hold 20 --teacher-ramp 20
    $PY -m tiny_voca_uz.evaluate --checkpoint "$S/run/inference.pt" --annotations "$S/annotations" --output "$S/eval" \
        --tag smoke --device "$DEVICE" --no-asr --per-voice 2 --novel 2 --train-subset 2
    $PY -m tiny_voca_uz.export --checkpoint "$S/run/inference.pt" --output "$S/run/smoke-exact.onnx" --external-noise
    $PY scripts/check_onnx.py --checkpoint "$S/run/inference.pt" --onnx "$S/run/smoke-exact.onnx" --output "$S/onnx-check" \
        | tail -3
    say "smoke test passed"
}

steps=("$@")
[ ${#steps[@]} -eq 0 ] && { sed -n '2,20p' "$0"; exit 1; }
[ "${steps[0]}" = all ] && steps=(download splits inspect coverage prepare annotate train evaluate export)
mkdir -p "$DATA"
for step in "${steps[@]}"; do
    case $step in
        download|splits|inspect|coverage|prepare|annotate|train|evaluate|smoke) $step ;;
        export) export_onnx ;;
        *) echo "unknown step: $step" >&2; exit 2 ;;
    esac
done
