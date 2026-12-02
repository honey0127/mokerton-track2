#!/usr/bin/env bash
# Pi 에서 한 번 실행 — 측정이 아닌 일만 한다 (12-02 인수인계 4-3·8-2, 보고서 빈칸).
#
# Pi 에서는 git pull 하지 않으므로 노트북에서 복사해 온다:
#   (노트북) scp submit\pi_tasks.sh submit\make_submission.sh honey@<IP>:~/bench/tools/
#   (Pi)     bash ~/bench/tools/pi_tasks.sh                  # 전부 (A 상태 기록 → B conf 0.25 AP → C 패키지 고정)
#            bash ~/bench/tools/pi_tasks.sh state | ap025 | hold   # 하나만
#
# 이 스크립트가 하지 않는 것: run.sh·08·venv 수정, pip/apt 설치·업그레이드, git pull, 30분 측정.
# 바뀌는 것: ~/bench/state_<날짜>.txt 와 ~/bench/eval_1201/pred_*_c025, ap40_*_c025.json 생성, (hold 단계) apt 고정 표시.
# 주의: A 단계가 HEF·run.sh 해시를 읽으므로 파일 캐시가 찬다. 콜드 측정은 반드시 재부팅 뒤에 한다(어차피 절차가 재부팅부터다).
set -u
cd "$HOME/mokerton" || { echo "~/mokerton 이 없다"; exit 1; }
STEP="${1:-all}"
TS=$(date +%m%d_%H%M)
STATE="$HOME/bench/state_$TS.txt"
HEF_W4=hailo/hef/D_640x192_w4_r20_perfmax.hef
HEF_I8=hailo/hef/D_640x192_perfmax.hef

if pgrep -f t2bench.py >/dev/null; then
  echo "[중단] t2bench.py 가 돌고 있다 — 측정이 끝난 뒤에 실행하세요"; exit 1
fi

state() {
  echo "== A. 현재 상태 기록 -> $STATE"
  {
    echo "# $(date '+%F %T')  $(hostname)  uptime $(cut -d' ' -f1 /proc/uptime)s"
    echo "## 실행 파일 (제출 짝 확인용)"
    md5sum run.sh hailo/08_harness_run.py hailo/07_board_pipeline.py
    sha256sum run.sh hailo/08_harness_run.py "$HEF_W4" "$HEF_I8" 2>&1
    echo "## run.sh 의 HEF·기본값 줄"
    grep -nE 'HEF=|PRELOAD=|PY=|inflight|--rgb' run.sh
    echo "## 공식 로그가 기록한 run.sh 해시 (env.json hashes) — 위 run.sh sha256 과 같아야 그 로그와 짝이다"
    for d in "$HOME/bench/D_cold_final" "$HOME/bench/D_warm_final"; do
      [ -f "$d/env.json" ] && python3 -c "import json,sys; e=json.load(open(sys.argv[1])); print(sys.argv[1], e.get('harness_version'), e.get('label'), e.get('hashes'))" "$d/env.json"
    done
    echo "## 툴체인·하드웨어"
    hailortcli --version 2>&1 | head -2
    hailortcli fw-control identify 2>&1 | grep -iE 'firmware|architecture|board'
    echo "pcie: $(cat /sys/bus/pci/devices/0001:01:00.0/current_link_speed 2>&1)"
    uname -r; python3 --version
    "$HOME/venv_hl/bin/python" -c "import cv2, numpy; print('venv_hl cv2', cv2.__version__, 'numpy', numpy.__version__)" 2>&1
    echo "## hailo 관련 패키지"
    dpkg-query -W -f='${Package} ${Version}\n' 2>/dev/null | grep -i hailo
    echo "## apt 고정 상태"; apt-mark showhold
    echo "## git (Pi 에서는 pull 하지 않는다)"; git log --oneline -3; git status --short | head -20
  } > "$STATE" 2>&1
  cat "$STATE"
}

ap025() {
  HEF="${HEF:-$HEF_W4}"
  TAG=$(basename "$HEF" .hef | sed 's/^D_640x192_//; s/_perfmax$//')
  [ "$TAG" = "perfmax" ] && TAG=int8
  OUTP="$HOME/bench/eval_1201/pred_${TAG}_c025"
  echo "== B. 임계값 0.25 AP — HEF $HEF -> $OUTP"
  if [ -d "$OUTP" ] && [ -n "$(ls -A "$OUTP" 2>/dev/null)" ]; then
    echo "  이미 있다 — 건너뜀 (다시 하려면 폴더 이름을 바꿔 두고 실행)"
  else
    PY=$HOME/venv_hl/bin/python MODEL=D PRELOAD=1000 SPLIT=splits/eval_val.txt \
      EXTRA="--hef $HEF --rgb cv2 --inflight 4 --once --conf 0.25 --dump $OUTP" \
      ./run.sh 2>&1 | grep -v '^ITER' | tail -5
  fi
  "$HOME/venv/bin/python" scripts/kitti_eval.py --gt data/kitti/training/label_2 \
    --pred "$OUTP" --split splits/eval_val.txt --tag "D_${TAG}_if4_cv5_c025" \
    --out "$HOME/bench/eval_1201/ap40_${TAG}_c025.json" --jsonl "$HOME/bench/eval_1201/results.jsonl" | tail -7
}

hold() {
  echo "== C. hailo 패키지 업그레이드 막기 (sudo 비밀번호를 물을 수 있다)"
  PKGS=$(dpkg-query -W -f='${Package}\n' 2>/dev/null | grep -i hailo | tr '\n' ' ')
  if [ -z "$PKGS" ]; then echo "  hailo 패키지를 찾지 못했다 — dpkg -l | grep -i hailo 로 직접 확인"; return; fi
  echo "  대상: $PKGS"
  # shellcheck disable=SC2086
  sudo apt-mark hold $PKGS && apt-mark showhold
  echo "  되돌리기: sudo apt-mark unhold $PKGS"
}

case "$STEP" in
  state) state ;;
  ap025) ap025 ;;
  hold)  hold ;;
  all)   state; ap025; hold; echo; echo "끝. $STATE 와 ap40_*_c025.json 을 노트북으로 가져가세요 (laptop_backup.ps1 가 같이 가져온다)." ;;
  *) echo "단계: state | ap025 | hold | all"; exit 2 ;;
esac
