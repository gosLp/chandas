#!/bin/bash
# Mirage Persistent Kernel vs its own PyTorch path on one A100, Qwen3-8B, batch 1.
set -u
source /usr/share/Modules/init/bash; module load cuda/12.8
ROOT=/storage/users/pratheekps/experiment/compiler/VCORE
OUT=$ROOT/results/$(date +%F)-athena-mpk
export MIRAGE_HOME=/storage/users/pratheekps/experiment/mirage-pwf-a100-cu128
export CUDA_HOME=$CUDA HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false CUDA_VISIBLE_DEVICES=0
PY=$HOME/miniconda3/envs/mirage-a100-cu128/bin/python
DEMO=$MIRAGE_HOME/demo/qwen3/demo.py
mkdir -p "$OUT"; cd "$OUT"
git -C $MIRAGE_HOME rev-parse HEAD > mirage_rev.txt; git -C $MIRAGE_HOME status --short >> mirage_rev.txt
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,utilization.memory,memory.used,power.draw \
  --format=csv,noheader,nounits -lms 200 -i 0 > gpu.csv &
SMI=$!; trap 'kill $SMI 2>/dev/null' EXIT
run() { tag=$1; shift; mkdir -p $tag; echo "== $tag: $*"; date +%s.%N > $tag.t0
  ( cd $tag && timeout 1500 $PY $DEMO "$@" --output-dir "$OUT/$tag" ) > $tag.log 2>&1; echo "rc=$?"; date +%s.%N > $tag.t1
  grep -E "per-token latency|Prompt length|Error|error:|Traceback" $tag.log | tail -4 | cut -c1-300; }
for step in ${*:-torch mpk mpk_long torch_long mpk_prof}; do
  case $step in
    torch)      run torch --ignore-eos --max-new-tokens 256 --save-tokens "$OUT/torch.json" ;;
    mpk)        run mpk --use-mirage --ignore-eos --max-new-tokens 256 --save-tokens "$OUT/mpk.json" ;;
    torch_long) run torch_long --ignore-eos --max-new-tokens 480 --max-seq-length 512 ;;
    mpk_long)   run mpk_long --use-mirage --ignore-eos --max-new-tokens 480 --max-seq-length 512 ;;
    mpk_L*)     L=${step#mpk_L}; run $step --use-mirage --ignore-eos --max-new-tokens 4000 --max-seq-length $L --save-tokens "$OUT/$step.json" ;;
    mpk_raw)    mkdir -p mpk_raw; echo "== mpk_raw"
                ( cd mpk_raw && timeout 1500 $PY $ROOT/bench/mpk_profile_wrap.py "$OUT/mpk_raw/buffer.npy" $DEMO --use-mirage \
                  --profiling --ignore-eos --max-new-tokens 4000 --max-seq-length 168 --output-dir "$OUT/mpk_raw" ) > mpk_raw.log 2>&1
                echo "rc=$?"; grep -E "per-token latency|\[wrap\]|Error|Traceback" mpk_raw.log | tail -4 | cut -c1-300
                $PY $ROOT/bench/mpk_trace.py "$OUT/mpk_raw/buffer.npy" "$OUT/mpk_raw/summary.json" ;;
    mpk_prof)   run mpk_prof --use-mirage --ignore-eos --max-new-tokens 64 --profiling --trace-name "$OUT/mpk_prof/trace" ;;
  esac
done
echo "== done $OUT"; ls "$OUT" "$OUT"/mpk | head -40
