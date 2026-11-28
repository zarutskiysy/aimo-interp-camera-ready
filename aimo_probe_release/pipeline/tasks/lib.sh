set -uo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../infra/env.sh"
SMALL="Qwen/Qwen3.5-4B Skywork/Skywork-OR1-Math-7B allenai/Olmo-3-7B-Think deepseek-ai/DeepSeek-R1-0528-Qwen3-8B"
MAIN_MODEL=openai/gpt-oss-120b
MODELS=${MODELS:-$SMALL}
EFFORT=${EFFORT:-}
TP=${TP:-1}
TIER=${TIER:-rec}
read -ra ALLOC <<< "$(echo "${CUDA_VISIBLE_DEVICES:-}" | tr ',' ' ')"
if [ ${#ALLOC[@]} -eq 0 ]; then
  ng=$(nvidia-smi -L 2>/dev/null | wc -l); ALLOC=(); for ((i = 0; i < ng; i++)); do ALLOC+=("$i"); done
fi
if [ -z "${GPUS:-}" ]; then
  GPUS=""
  for ((i = 0; i + TP <= ${#ALLOC[@]}; i += TP)); do
    slot=$i; for ((j = i + 1; j < i + TP; j++)); do slot+=",$j"; done
    GPUS+="$slot "
  done
  GPUS=${GPUS:-0}
fi
read -ra GPU_LIST <<< "$GPUS"
phys() { local -a out=(); local i; IFS=',' read -ra L <<< "$1"; for i in "${L[@]}"; do out+=("${ALLOC[$i]:-$i}"); done; (IFS=,; echo "${out[*]}"); }
cd "$P"
cfg() { local m=${1#*/}; [ -n "$EFFORT" ] && echo "$m-$EFFORT" || echo "$m"; }
eff() { [ -n "$EFFORT" ] && echo "--effort $EFFORT"; }
caps() { [[ $1 == *Olmo* ]] && echo "--max-tokens 64000 --max-model-len 65536"; }
FAILS=0
# one model queue per GPU slot; exit code 1 if any run of any model failed
run_models() {
  local fn=$1 n=${#GPU_LIST[@]} i=0 s p rc=0
  local -a q=() pids=()
  for m in $MODELS; do q[$((i % n))]+="$m "; i=$((i + 1)); done
  for s in $(seq 0 $((n - 1))); do
    (FAILS=0; g=$(phys "${GPU_LIST[$s]}"); for m in ${q[$s]:-}; do $fn "$m" "$g" || FAILS=$((FAILS + 1)); done; [ $FAILS -eq 0 ]) &
    pids+=($!)
  done
  for p in "${pids[@]}"; do wait $p || rc=1; done
  return $rc
}
# gpu <gpus> <log> <command...>: run and check the exit code; on failure print the log tail
gpu() {
  local g=$1 log=$2 rc; shift 2
  CUDA_VISIBLE_DEVICES=$g "$@" >> $log 2>&1; rc=$?
  [ $rc = 0 ] || { FAILS=$((FAILS + 1)); echo "$(date +%T) FAILED rc=$rc: $2 $3 $4 (see $log)"; tail -5 $log | sed 's/^/    /'; }
  return $rc
}
sample() {
  local m=$1 g=$2 input=$3 set=$4 n=$5 seed=${6:-0} rc
  [ -s "$input" ] || { echo "skip $(cfg $m) $set: no input"; return 0; }
  gpu $g $LOGS/gen_$(cfg $m)_$set.log $VLLM_PY gen/sample.py --model $m --input $input --out $RUNS/$(cfg $m)/$set --n $n --seed $seed --tp $TP $(eff) $(caps $m) ${SAMPLE_ARGS:-}; rc=$?
  [ $rc = 0 ] && echo "$(date +%T) done $(cfg $m) $set"
  return $rc
}
