# 본선 초기안 (2026-11-21) — 최종 구성과 무관

11/18 운영진 공지(선언서·하네스 방식)를 반영하기 전에 만든 계획과 도구다. 당시 근거는 대회 안내 초안의
배점(구동 30 / 성능 30 / 정확도 20 / 발표 20)과 일정(11/30 보고서)이었고, 11/22 팀 정정으로 보류·폐기됐다.

- `DECISION_FINAL.md`: 1280/640 모델 선택 규칙 — 본선 채점(선언서 대비 달성)과 무관해 폐기
- `07_board_fast.py`, `hailo_rt.py`, `08_demo.py`, `09_requant.py`, `run_board_final.sh`, `summarize_final.py`, `make_head_onnx.py`:
  보드 측정·시연·재양자화 도구. 팀 하네스 실행기 `hailo/07_board_pipeline.py`, `08_harness_run.py`, `09_harness_batch.py` 와
  번호가 겹쳐 혼동을 피하려고 옮겼다. 하네스 실행 경로(run.sh → 08 → 07 → 04)는 이 폴더의 어떤 파일도 쓰지 않는다.
- `final_draft.md`, `FINAL_TODO.md`: 옛 배점 기준 보고서 초안과 할 일 목록

본선 최종 구성·결과는 하네스 로그와 최종 결과보고서를 본다.
