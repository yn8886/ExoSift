#!/usr/bin/env bash
set -euo pipefail

markets=(NP PJM BE FR DE)
if [[ $# -gt 0 && $1 != --* ]]; then
  markets=("${1^^}")
  shift
fi

for market in "${markets[@]}"; do
  # Table A.2: d_model, d_ff, e_layers, relation_weight, route_margin
  case "$market" in
    NP)  params="1024  512 3 1 0.25" ;;
    PJM) params="1024 2048 3 5 1.00" ;;
    BE)  params="512   512 3 1 0.25" ;;
    FR)  params="1024 2048 2 2 1.00" ;;
    DE)  params="512  2048 3 2 1.00" ;;
    *) echo "Expected NP, PJM, BE, FR or DE" >&2; exit 2 ;;
  esac
  read -r d_model d_ff e_layers relation_weight route_margin <<< "$params"

  python -u run.py \
    --task_name long_term_forecast --is_training 1 \
    --model_id "${market}_24" --model ExoSift \
    --data custom --root_path ./dataset/ --data_path "${market}.csv" \
    --features MS --target OT --freq h --enc_in 3 --c_out 1 \
    --seq_len 168 --label_len 0 --pred_len 24 --patch_len 24 \
    --d_model "$d_model" --d_ff "$d_ff" --e_layers "$e_layers" --n_heads 8 \
    --dropout 0.1 --activation gelu --embed timeF \
    --relation_weight "$relation_weight" --route_margin "$route_margin" \
    --batch_size 64 --train_epochs 30 --patience 5 --num_workers 0 \
    --learning_rate 0.0001 --lradj type1 --seed 2056 --itr 1 "$@"
done
