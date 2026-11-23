#!/bin/bash

# Each line is: k1 x1 y1 k2 x2 y2
full_conn_list=(
  "1 0 0 1 5 5"
  "1 0 5 1 5 10"
  "1 10 10 1 15 15"
  "1 10 15 1 15 20"
)

source /usr/local/share/pynq-venv/bin/activate &&
export XILINX_XRT=/usr

for conn in "${full_conn_list[@]}"; do
  # Extract each value
  read -r k1 x1 y1 k2 x2 y2 <<< "$conn"

  dirname="./data/snn_${k1}_${x1}_${y1}_${k2}_${x2}_${y2}"
  echo "Creating directory: $dirname"
  sudo mkdir -p "$dirname"

  echo "Running: snn_sample_hw.py --conn12 $k1 $x1 $y1 --conn21 $k2 $x2 $y2 --datadir $dirname"
  sudo -E python3 ./examples/snn_sample_hw.py \
    --conn12 $k1 $x1 $y1 \
    --conn21 $k2 $x2 $y2 \
    --datadir "$dirname" \
    --skip_break
done