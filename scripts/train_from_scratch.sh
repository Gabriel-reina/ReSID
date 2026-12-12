#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 || $# -gt 2 ]]; then
  echo "Usage: bash scripts/train_from_scratch.sh NEW_RUN_DIRECTORY [MINIONEREC_AMAZON_DIRECTORY]" >&2
  exit 2
fi

root=$1
mkdir -p "$(dirname "$root")"
mkdir "$root"
mkdir "$root/configs"
cp configs/frozen.json "$root/configs/"
cp MANIFEST.sha256.json "$root/"
data_args=()
if [[ $# -eq 2 ]]; then
  data_args=(--data-source "$2")
fi
python -B -m sid_retrieval.setup_inputs --root "$root" --data-only ${data_args[@]+"${data_args[@]}"}

for dataset in industrial office; do
  artifacts="$root/artifacts/$dataset"
  tokenizers="$root/tokenizers/$dataset"
  tokenize() {
    python -B -m sid_retrieval.tokenization --root "$root" --dataset "$dataset" "$@"
  }
  train() {
    python -B -m sid_retrieval.training --root "$root" --dataset "$dataset" "$@"
  }
  train_projection() {
    train --method projection --artifact "$1" --output "$2"
    cp "$2/projection.pt" "$2/text_features.npz" "$1/"
  }

  if [[ "$dataset" == industrial ]]; then
    tokenize --method controlled --threads 4 --output "$tokenizers/controlled"
  else
    tokenize --method controlled --threads 2 --parallel6x16-threads 4 --output "$tokenizers/controlled"
  fi
  gr_args=()
  if [[ "$dataset" == industrial ]]; then gr_args=(--patience 4); fi
  train --method ours --threads 4 ${gr_args[@]+"${gr_args[@]}"} --artifact "$tokenizers/controlled/parallel6x16" --output "$artifacts/ours"
  train_projection "$artifacts/ours" "$root/projections/$dataset/parallel6x16"

  if [[ "$dataset" == industrial ]]; then gr_args+=(--threads 4); fi
  for variant in serial3x256 parallel3x256 serial6x16; do
    destination="$artifacts/representations/$variant"
    code_size=256
    if [[ "$dataset" == industrial && "$variant" == parallel3x256 ]]; then code_size=0; fi
    if [[ "$variant" == serial6x16 ]]; then
      code_size=16
      if [[ "$dataset" == office ]]; then destination="$artifacts/serial_full"; fi
    fi
    train --method ours ${gr_args[@]+"${gr_args[@]}"} --code-size "$code_size" --artifact "$tokenizers/controlled/$variant" --output "$destination"
  done
  if [[ "$dataset" == office ]]; then
    train_projection "$artifacts/serial_full" "$root/projections/$dataset/serial6x16"
  fi

  # CRAB needs both the TIGER tokenizer and the trained TIGER retriever.
  for method in rqvae tiger onerec ghost sa2crq crab; do
    if [[ "$method" == crab ]]; then
      tokenize --method crab --tiger-artifact "$tokenizers/tiger" --output "$tokenizers/crab"
      train --method crab --artifact "$tokenizers/crab" --tiger-artifact "$artifacts/tiger" --output "$artifacts/crab"
    else
      tokenizer_args=()
      if [[ "$method" == tiger ]]; then tokenizer_args=(--rqvae-artifact "$tokenizers/rqvae"); fi
      tokenize --method "$method" --output "$tokenizers/$method" ${tokenizer_args[@]+"${tokenizer_args[@]}"}
      train --method "$method" --artifact "$tokenizers/$method" --output "$artifacts/$method"
    fi
  done
done
