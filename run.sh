#!/usr/bin/env bash
# 트랙2 본선 하네스가 실행하는 스크립트.
#
#   python3 t2bench.py --run ./run.sh --minutes 30 --out logs/D_pipeline --team 팀명 \
#       --hef hailo/hef/D_640x192.hef
#
# 환경변수로 구성을 고른다 (기본: D, 파이프라인, 포화 입력).
#   MODEL=B|D            B = 1280x384, D = 640x192
#   MODE=pipeline|serial
#   RATE=0|10|30         입력 속도 제한(Hz). 0 = 제한 없음
#   PRELOAD=200          메모리에 올려 순환할 이미지 장수
#   PY=~/venv/bin/python 파이썬 경로
#   EXTRA="..."          08_harness_run.py 에 그대로 넘길 추가 옵션
set -eu
cd "$(dirname "$(readlink -f "$0")")"

MODEL="${MODEL:-D}"
MODE="${MODE:-pipeline}"
RATE="${RATE:-0}"
PRELOAD="${PRELOAD:-50}"
PY="${PY:-$HOME/venv_hl/bin/python}"
[ -x "$PY" ] || PY=python3

case "$MODEL" in
  B) HEF=hailo/hef/B_1280x384.hef; SZ=1280x384 ;;
  D) HEF=hailo/hef/D_640x192_perfmax.hef;  SZ=640x192 ;;
  *) echo "MODEL 은 B 또는 D" >&2; exit 2 ;;
esac

# exec: 이 셸을 파이썬으로 바꾼다 → 하네스가 보는 pid(메모리 측정 대상)가 파이썬 프로세스가 된다.
# shellcheck disable=SC2086
exec "$PY" -u hailo/08_harness_run.py --hef "$HEF" --imgsz "$SZ" \
    --images "${IMAGES:-data/kitti/training/image_2}" --split "${SPLIT:-splits/holdout.txt}" \
    --mode "$MODE" --rate "$RATE" --preload "$PRELOAD" ${EXTRA:---rgb cv2 --inflight 4}
