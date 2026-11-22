#!/usr/bin/env bash
# 개선 후보 짧은 시험 (각 2분). B 파이프라인 30분 측정이 끝나면 자동으로 시작한다.
# 직렬 30분 측정 2종(run_all.sh의 남은 순서)은 취소하고, 직렬은 2분 비교용으로 대신한다.
cd ~/mokerton && source ~/venv/bin/activate
until grep -q "=== B pipeline 시작" ~/bench/run_all.log; do sleep 10; done
# 반복문(run_all.sh)만 멈춘다. 이미 돌고 있는 B 측정(t2bench)은 끝까지 간다.
while pgrep -f run_all.sh >/dev/null || pgrep -f t2bench.py >/dev/null; do
  pkill -f run_all.sh; sleep 10
done
echo "=== B 30분 측정 끝, 시험 시작 $(date +%T)"
mkdir -p ~/bench/try
DH=hailo/hef/D_640x192.hef; DP=hailo/hef/D_640x192_perfmax.hef; BH=hailo/hef/B_1280x384.hef
t() {  # t 이름 HEF [환경변수=값 ...]
  local name=$1 hef=$2 temp=0; shift 2
  for i in $(seq 90); do
    temp=$(vcgencmd measure_temp | grep -o '[0-9.]*' | head -1)
    awk "BEGIN{exit !($temp<48)}" && break; sleep 10
  done
  echo "=== $name 시작 $(date +%T) 온도 $temp"
  env "$@" python3 t2bench.py --run ./run.sh --minutes 2 --out ~/bench/try/$name \
      --team IBIZAGO --hef $hef > ~/bench/try/$name.out 2>&1
  grep -E "처리율|지연 p50|주의" ~/bench/try/$name.out
}
t D_ser    $DH MODEL=D MODE=serial
t D_q1     $DH MODEL=D EXTRA="--qdepth 1"
t D_q1s3   $DH MODEL=D EXTRA="--qdepth 1 --slots 3"
t Dp       $DP MODEL=D EXTRA="--hef $DP"
t Dp_q1    $DP MODEL=D EXTRA="--hef $DP --qdepth 1"
t D_pre50  $DH MODEL=D PRELOAD=50
t D_r30    $DH MODEL=D RATE=30
t B_ser    $BH MODEL=B MODE=serial
t B_q1     $BH MODEL=B EXTRA="--qdepth 1"
t B_r30    $BH MODEL=B RATE=30
echo "=== 전체 끝 $(date +%T)"
