#!/usr/bin/env bash
# 최종 제출 zip 만들기 (안내문 6절·보고서 양식의 4폴더 구조). Pi 에서, 최종 구성이 정해진 뒤(12/9) 실행.
#
#   bash ~/bench/tools/make_submission.sh      (노트북에서 scp 로 ~/bench/tools/ 에 복사해 둔 것)
#   # INT8 로 정했으면:
#   LOG_COLD=~/bench/D_cold_final_int8 LOG_WARM=~/bench/D_warm_final_int8 \
#   PRED=~/bench/eval_1201/pred_cv5 AP_JSON=~/bench/eval_1201/ap40_<INT8>.json bash ~/bench/tools/make_submission.sh
#
# 원본은 읽기만 한다. 결과: ~/bench/submission/트랙2_본선_IBIZAGO_제출물.zip (+ 같은 이름 폴더)
# 마지막에 eval/ 만으로 점수를 다시 계산해 AP_JSON 과 같은지 확인한다.
set -eu
cd "$HOME/mokerton"
TEAM=IBIZAGO
LOG_COLD="${LOG_COLD:-$HOME/bench/D_cold_final}"
LOG_WARM="${LOG_WARM:-$HOME/bench/D_warm_final}"
PRED="${PRED:-$HOME/bench/eval_1201/pred_w4_r20}"
PRED_C025="${PRED_C025:-}"
AP_JSON="${AP_JSON:-$HOME/bench/eval_1201/ap40_w4_r20.json}"
GT_DIR="${GT_DIR:-data/kitti/training/label_2}"
EVAL_SPLIT=splits/eval_val.txt
OUTROOT="$HOME/bench/submission"
PKG="$OUTROOT/트랙2_본선_${TEAM}_제출물"
ZIP="$OUTROOT/트랙2_본선_${TEAM}_제출물.zip"

die() { echo "[중단] $*" >&2; exit 1; }
[ -d "$LOG_COLD" ] || die "콜드 로그 폴더 없음: $LOG_COLD"
[ -f "$LOG_COLD/result.json" ] || die "$LOG_COLD/result.json 없음"
[ -d "$PRED" ] || die "예측 폴더 없음: $PRED"
[ -e "$PKG" ] && die "$PKG 가 이미 있다 — 이름을 바꿔 두고 다시 실행"

# run.sh 가 쓰는 HEF 를 run.sh 에서 읽는다 (MODEL=D 기본)
HEF=$(sed -n 's/^ *D) *HEF=\([^;]*\);.*/\1/p' run.sh | head -1)
[ -n "$HEF" ] && [ -f "$HEF" ] || die "run.sh 에서 D 의 HEF 경로를 읽지 못했다 (HEF=$HEF)"

# 1) 짝 확인: 공식 로그가 기록한 run.sh 해시 == 지금 run.sh
RUN_SHA=$(sha256sum run.sh | cut -d' ' -f1)
LOG_SHA=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1])).get('hashes',{}).get('run.sh',''))" "$LOG_COLD/env.json")
echo "run.sh sha256  지금 $RUN_SHA"
echo "               로그 $LOG_SHA  ($LOG_COLD/env.json)"
[ "$RUN_SHA" = "$LOG_SHA" ] || die "run.sh 가 공식 로그를 잰 run.sh 와 다르다. 제출하는 run.sh·로그·HEF 는 같은 구성의 짝이어야 한다"
HV=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['harness_version'])" "$LOG_COLD/result.json")
echo "하네스 $HV, HEF $HEF"

mkdir -p "$PKG"/{bench,logs,eval,src}

# 2) bench/ — 저장소와 같은 상대 경로로 둬서 run.sh 가 그대로 돈다 (KITTI 이미지는 넣지 않는다)
mkdir -p "$PKG/bench/hailo/hef" "$PKG/bench/scripts" "$PKG/bench/splits" "$PKG/bench/model_scripts"
cp -p run.sh "$PKG/bench/"
cp -p "$HEF" "$PKG/bench/hailo/hef/"
cp -p hailo/08_harness_run.py hailo/07_board_pipeline.py hailo/04_emulate_eval.py "$PKG/bench/hailo/"
cp -p scripts/common.py "$PKG/bench/scripts/"
cp -p splits/holdout.txt "$PKG/bench/splits/"
case "$HEF" in
  *w4_r20*) cp -p hailo/results/D/int4/w4_r20.alls hailo/results/D/int4/perfmax.alls "$PKG/bench/model_scripts/" ;;
  *)        cp -p hailo/results/D/model_script.alls hailo/results/D/int4/perfmax.alls "$PKG/bench/model_scripts/" 2>/dev/null || true ;;
esac
cp -p hailo/results/D/calib_filelist.txt "$PKG/bench/model_scripts/" 2>/dev/null || true
cat > "$PKG/bench/README.txt" <<EOF
실행 환경: Raspberry Pi 5 8GB + AI HAT+ 2 (Hailo-10H), Pi OS Trixie 64-bit, HailoRT 5.1.1 / 펌웨어 5.1.1
HEF: $(basename "$HEF")  (DFC 5.4.0, model_scripts/ 의 .alls 로 양자화·컴파일)
파이썬: python3 -m venv --system-site-packages ~/venv_hl && ~/venv_hl/bin/pip install opencv-python-headless==5.1.0.95
        (시스템 python3-hailort 를 상속한다. numpy 2.2.4)
입력:   KITTI 2D Object training image_2 를 data/kitti/training/image_2 에 둔다 (라이선스상 동봉하지 않음).
        splits/holdout.txt 앞 50장을 시작할 때 디코드해 메모리에서 순환한다.
측정:   python3 t2bench.py --run ./run.sh --minutes 30 --out <폴더> --team $TEAM --label cold --hef hailo/hef/$(basename "$HEF")
        (재부팅 → 2분 대기 → 시작. 환경변수 없이 run.sh 기본값으로 돈다)
run.sh sha256: $RUN_SHA
EOF

# 3) logs/ — 하네스 출력 폴더 통째로, 이름·내용 그대로
cp -a "$LOG_COLD" "$PKG/logs/"
[ -d "$LOG_WARM" ] && cp -a "$LOG_WARM" "$PKG/logs/" || echo "웜 로그 없음 — 건너뜀"

# 4) eval/ — 예측, 정답, 채점 스크립트, 평가셋 목록과 해시
mkdir -p "$PKG/eval/pred" "$PKG/eval/gt" "$PKG/eval/scripts" "$PKG/eval/third_party" "$PKG/eval/splits"
cp -p "$PRED"/*.txt "$PKG/eval/pred/"
[ -n "$PRED_C025" ] && [ -d "$PRED_C025" ] && { mkdir -p "$PKG/eval/pred_conf025"; cp -p "$PRED_C025"/*.txt "$PKG/eval/pred_conf025/"; }
while read -r i; do [ -n "$i" ] && cp -p "$GT_DIR/$i.txt" "$PKG/eval/gt/"; done < "$EVAL_SPLIT"
cp -p scripts/kitti_eval.py scripts/common.py "$PKG/eval/scripts/"
for b in scripts/kitti_bootstrap.py "$(dirname "$0")/kitti_bootstrap.py"; do [ -f "$b" ] && { cp -p "$b" "$PKG/eval/scripts/"; break; }; done || true
cp -rp third_party/kitti_object_eval_python "$PKG/eval/third_party/"
find "$PKG/eval/third_party" -name '__pycache__' -prune -exec rm -rf {} + 2>/dev/null || true
cp -p "$EVAL_SPLIT" "$PKG/eval/splits/"
[ -f "$AP_JSON" ] && cp -p "$AP_JSON" "$PKG/eval/"
NP=$(ls "$PKG/eval/pred" | wc -l); NG=$(ls "$PKG/eval/gt" | wc -l); NS=$(wc -w < "$EVAL_SPLIT")
[ "$NP" = "$NS" ] && [ "$NG" = "$NS" ] || die "개수 불일치: 목록 $NS, 예측 $NP, 정답 $NG"
( cd "$PKG/eval" && sha256sum splits/eval_val.txt > SHA256SUMS && find pred gt -type f | sort | xargs sha256sum >> SHA256SUMS )
cat > "$PKG/eval/README.txt" <<EOF
재계산 (Python 3 + numpy + numba):
  cd eval && python3 scripts/kitti_eval.py --gt gt --pred pred --split splits/eval_val.txt --out /tmp/ap.json --jsonl /tmp/ap.jsonl
기대값: $(basename "$AP_JSON") 의 mAP/Moderate. 예측은 30분 측정과 같은 HEF·전처리·디코드로, 측정 구간 밖에서 eval_val 1000장을 한 장씩 한 번 통과시켜 만들었다(conf 0.001).
평가셋 목록·예측·정답 해시: SHA256SUMS (sha256sum -c SHA256SUMS)
EOF

# 5) src/
echo "https://github.com/honey0127/mokerton-track2  (브랜치 final/hailo-convert, 커밋 $(git rev-parse --short HEAD) — Pi 작업 폴더 기준. 제출 태그는 보고서 2절 참조)" > "$PKG/src/LINK.txt"

# 6) 전체 해시와 압축
( cd "$PKG" && find . -type f ! -name MANIFEST.sha256 | sort | xargs sha256sum > MANIFEST.sha256 )
( cd "$OUTROOT" && if command -v zip >/dev/null; then zip -qr "$(basename "$ZIP")" "$(basename "$PKG")"; \
  else python3 -m zipfile -c "$(basename "$ZIP")" "$(basename "$PKG")"; fi )

# 7) 검증: eval/ 만으로 다시 채점
echo "== eval/ 만으로 재채점"
GOT=$(cd "$PKG/eval" && PYTHONDONTWRITEBYTECODE=1 "${SCORE_PY:-$HOME/venv/bin/python}" scripts/kitti_eval.py --gt gt --pred pred --split splits/eval_val.txt \
      --out /tmp/ap_check.json --jsonl /tmp/ap_check.jsonl | sed -n 's/.*공식 점수[^:]*: *\([0-9.]*\).*/\1/p')
WANT=$([ -f "$AP_JSON" ] && python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['mAP/Moderate'])" "$AP_JSON" || echo "?")
echo "  재채점 $GOT  /  기록 $WANT"
[ "$GOT" = "$WANT" ] || echo "  [주의] 다르다 — 예측 폴더와 AP_JSON 이 같은 구성인지 확인"
du -sh "$PKG"/* "$ZIP"
echo "끝: $ZIP  (보고서 docx 는 따로 첨부)"
