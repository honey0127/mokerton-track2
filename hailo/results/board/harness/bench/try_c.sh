#!/usr/bin/env bash
# 동시 처리 상한 시험 (각 2분). 결과: ~/bench/try3/<이름>/
cd ~/mokerton && source ~/venv/bin/activate
mkdir -p ~/bench/try3
DP=hailo/hef/D_640x192_perfmax.hef; BH=hailo/hef/B_1280x384.hef
t() {  # t 이름 HEF [환경변수=값 ...]
  local name=$1 hef=$2 temp=0; shift 2
  for i in $(seq 90); do
    temp=$(vcgencmd measure_temp | grep -o '[0-9.]*' | head -1)
    awk "BEGIN{exit !($temp<48)}" && break; sleep 10
  done
  echo "=== $name 시작 $(date +%T) 온도 $temp"
  env "$@" python3 t2bench.py --run ./run.sh --minutes 2 --out ~/bench/try3/$name \
      --team IBIZAGO --hef $hef > ~/bench/try3/$name.out 2>&1
  grep -E "처리율|지연 p50" ~/bench/try3/$name.out
}
t B_cvt_q1   $BH MODEL=B EXTRA="--rgb cv2 --qdepth 1"
t B_cvt_if5  $BH MODEL=B EXTRA="--rgb cv2 --inflight 5"
t B_cvt_if6  $BH MODEL=B EXTRA="--rgb cv2 --inflight 6"
t Dp_cvt_if5 $DP MODEL=D EXTRA="--hef $DP --rgb cv2 --inflight 5"
t Dp_cvt_if6 $DP MODEL=D EXTRA="--hef $DP --rgb cv2 --inflight 6"
echo "=== 전체 끝 $(date +%T)"
