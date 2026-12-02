# 최종 제출 도구 (2026-12-02)

| 파일 | 어디서 | 하는 일 |
|---|---|---|
| `pi_tasks.sh` | Pi | 상태 기록(해시·버전·run.sh↔공식 로그 짝), conf 0.25 AP, hailo 패키지 apt 고정. 측정·설치·수정은 하지 않는다 |
| `laptop_backup.ps1` | 노트북 PowerShell | Pi 로그를 `C:\pi_logs` 로 복사 (이미 있는 폴더는 덮어쓰지 않음) |
| `report_numbers.py` | 노트북/어디서나 | 하네스 로그 폴더 → 보고서 1·5·6절 숫자와 6절 그림 |
| `make_submission.sh` | Pi (최종 구성 확정 후) | `bench/ logs/ eval/ src/` 4폴더 zip. run.sh↔로그 해시가 다르면 멈추고, 끝에 eval/ 만으로 재채점 |
| `report/fill_report.py` | 어디서나 (python-docx) | 운영진 보고서 양식 docx 에 내용을 채운다. `--variant int8|w4`, `--numbers` 로 report_numbers.py 의 numbers.json 을 주면 1·5·6·8절 숫자와 달성 체크, `--fig-dir` 로 6절 그림까지 넣는다. 양식 파일은 저장소에 없으니 `--form` 으로 지정 |
| `report/docx2md.py` | 어디서나 | 채운 보고서 docx → md (팀 공유·검토용) |
| `../scripts/kitti_bootstrap.py` | 어디서나 | eval_val AP40 bootstrap 95% 구간 (보고서 7절) |

모두 클라우드에서 가짜 데이터와 실제 하네스 0.9.2 출력으로 시험했다. Pi 실물에서는 아직 돌려 보지 않았다.

Pi 에서는 `git pull` 하지 않는다(현장 재현까지 작업 폴더 고정). 필요한 파일만 노트북에서 복사한다:

```
scp submit\pi_tasks.sh submit\make_submission.sh scripts\kitti_bootstrap.py honey@<IP>:~/bench/tools/
```
