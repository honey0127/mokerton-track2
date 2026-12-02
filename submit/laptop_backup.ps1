# 노트북(Windows PowerShell)에서 Pi 로그를 C:\pi_logs 로 가져온다 (12-01 인수인계 8-1).
#
#   powershell -ExecutionPolicy Bypass -File laptop_backup.ps1 -Ip 192.168.137.95
#
# Pi IP 는 핫스팟 "연결된 장치" 목록에서 매번 확인. 로그 폴더는 이름·내용을 바꾸지 않는다.
# 이미 있는 폴더는 덮어쓰지 않고 건너뛴다 (예전에 가져온 원본 보호). 다시 받으려면 그 폴더 이름을 먼저 바꿔 둔다.
param([Parameter(Mandatory = $true)][string]$Ip, [string]$User = "honey", [string]$Dest = "C:\pi_logs")

New-Item -ItemType Directory -Force -Path $Dest | Out-Null
$items = @(
  "bench/D_cold_final", "bench/D_warm_final", "bench/official_final.log",
  "bench/eval_1201", "bench/try_1201", "bench/D_cold_1128", "bench/D_warm_1128"
)
foreach ($it in $items) {
  $name = Split-Path $it -Leaf
  $local = Join-Path $Dest $name
  if (Test-Path $local) { Write-Host "건너뜀 (이미 있음): $local"; continue }
  Write-Host "가져오는 중: ~/$it"
  scp -q -r "${User}@${Ip}:~/$it" "$Dest\"
  if ($LASTEXITCODE -ne 0) { Write-Host "  실패: ~/$it (없거나 접속 문제)" -ForegroundColor Yellow }
}
# 상태 기록은 매번 새 이름이라 항상 가져온다
scp -q "${User}@${Ip}:~/bench/state_*.txt" "$Dest\" 2>$null

Write-Host ""
Write-Host "== 확인: 공식 로그 폴더의 파일"
Get-ChildItem (Join-Path $Dest "D_cold_final") -ErrorAction SilentlyContinue | Select-Object Name, Length
Write-Host ""
Write-Host "다음: $Dest 폴더를 통째로 클라우드(구글 드라이브 등)에 한 벌 더 올리세요."
Write-Host "보고서용: D_cold_final 의 result.json, env.json, samples.csv 를 Claude 에게 보내면 5·6절 숫자와 그림을 채웁니다."
