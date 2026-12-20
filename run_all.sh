#!/usr/bin/env bash
#(linux) trenuje wszystkie modele dla danych horyzontów i porównuje je na zbiorze 2016
set -e
for h in 15; do
  for m in sunset resnet18 mobilenet_v3_small cnn_lstm; do
    echo "=== $m, horyzont $h min ==="
    python train.py --model "$m" --horizon "$h"
  done
done
python evaluate.py
