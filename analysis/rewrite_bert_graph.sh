#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
work_dir=$(mktemp -d)
trap 'rm -f "$work_dir/rewrite_bert_graph"; rmdir "$work_dir"' EXIT
"${CXX:-c++}" -std=c++17 -O2 -IPlatform/sw/project -Itflite-micro \
  -Itflite-micro/third_party/flatbuffers/include analysis/rewrite_bert_graph.cc \
  -o "$work_dir/rewrite_bert_graph"
"$work_dir/rewrite_bert_graph" "$@" --ffn-order analysis/ffn_order.txt
