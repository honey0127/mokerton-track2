#!/usr/bin/env bash
# B 전처리 병렬화 시험 (각 2분). 결과: ~/bench/try2/<이름>/
cd ~/mokerton && source ~/venv/bin/activate
mkdir -p ~/bench/try2
DP=hailo/hef/D_640x192_perfmax.hef; BH=hailo/hef/B_1280x384.hef
t() {  # t 이름 HEF [환경변수=값 ...]
  local name=$1 hef=$2 temp=0; shift 2
  for i in $(seq 90); do
    temp=$(vcgencmd measure_temp | grep -o '[0-9.]*' | head -1)
    awk "BEGIN{exit !($temp<48)}" && break; sleep 10
  done
  echo "=== $name 시작 $(date +%T) 온도 $temp"
  env "$@" python3 t2bench.py --run ./run.sh --minutes 2 --out ~/bench/try2/$name \
      --team IBIZAGO --hef $hef > ~/bench/try2/$name.out 2>&1
  grep -E "처리율|지연 p50" ~/bench/try2/$name.out
}
t B_cvt      $BH MODEL=B EXTRA="--rgb cv2"
t B_r2       $BH MODEL=B EXTRA="--readers 2"
t B_r2cvt    $BH MODEL=B EXTRA="--readers 2 --rgb cv2"
t B_r3cvt    $BH MODEL=B EXTRA="--readers 3 --rgb cv2"
t Dp_q1cvt   $DP MODEL=D EXTRA="--hef $DP --qdepth 1 --rgb cv2"
t Dp_q1r2cvt $DP MODEL=D EXTRA="--hef $DP --qdepth 1 --readers 2 --rgb cv2"
echo "=== 전체 끝 $(date +%T)"
