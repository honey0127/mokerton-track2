# 본선 최종 제출 기록 (2026-12-09)

최종 구성: INT8 (선언서 2절대로 전 층 8비트)

| 파일 | 해시 |
|---|---|
| `run.sh` | sha256 `9b806c48ecd5484b0ddb0e173d5dfaa1acf85129b06607fa4abf2f5a074112fb` (공식 로그 env.json의 hashes.run.sh와 같음) |
| `hailo/hef/D_640x192_perfmax.hef` | sha256 `da393c4f795160a58f29e3fb15b1f00715252dda2259f64bd88ea361f3cdefe8` |
| `hailo/08_harness_run.py` | md5 `7dc6016d0cf1b9ae3adeb94a0b7a0bf3` (11-20 이후 변경 없음) |

공식 측정: 2026-12-09 20:15 콜드 30분 (하네스 0.9.2, 재부팅 2분 뒤 시작)
처리율 479.78 /s · p50 8.154 / p99 10.063 ms · 피크 메모리 137.8 MB · 콜드 스타트 1.555 s · 첫 1분 제외 변화율 1.0021 · throttled=0x0
품질 eval_val 1000장 Moderate AP40 88.59 (Car 97.00 / Pedestrian 81.91 / Cyclist 86.87), 95% 구간 [86.55, 90.83]

추가: 웜 10분 479.90 /s, 60분 연속 481.17 /s (변화율 1.0018).
12-09 같은 구성으로 다시 만든 eval_val 예측 1,000개가 12-01 예측과 바이트 단위로 같다 (이어 붙인 sha256 be21e953…).

이 run.sh는 하네스가 환경변수 없이 실행한다. 기본값: MODEL=D, PRELOAD=50, PY=~/venv_hl/bin/python, --rgb cv2 --inflight 4.
~/venv_hl: `python3 -m venv --system-site-packages ~/venv_hl && ~/venv_hl/bin/pip install opencv-python-headless==5.1.0.95`
보고서 채우기: `submit/report/fill_report_int8_1209.py` (12-09 판, 운영진 양식 docx가 필요하다).
로그·예측·HEF 원본은 제출 zip(트랙2_본선_IBIZAGO_제출물.zip)에 있다.
