#!/usr/bin/env bash
cd ~/mokerton && source ~/venv/bin/activate
for cfg in "D pipeline" "B pipeline" "D serial" "B serial"; do set -- $cfg
  for i in $(seq 90); do
    t=$(vcgencmd measure_temp | grep -o '[0-9.]*' | head -1)
    awk "BEGIN{exit !($t<48)}" && break; sleep 10
  done
  echo "=== $1 $2 시작 $(date +%T) 온도 $t"
  hef=$(ls hailo/hef/${1}_*x*.hef | grep -v perfmax)
  MODEL=$1 MODE=$2 python3 t2bench.py --run ./run.sh --minutes 30 \
      --out ~/bench/${1}_$2 --team IBIZAGO --hef $hef
done
echo "=== 전체 끝 $(date +%T)"
