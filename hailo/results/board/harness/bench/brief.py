#!/usr/bin/env python3
"""하네스 결과 폴더 여러 개를 한 줄씩 요약한다.
   python3 ~/bench/brief.py ~/bench/D_pipeline ~/bench/try/*/
정상/s = 첫 1분(콜드 스타트 포함)을 뺀 분당 처리 수의 평균 ÷ 60."""
import json, os, sys

nan = float("nan")
print(f"{'이름':<10}{'정상/s':>8}{'전체/s':>8}{'p50':>7}{'p99':>7}{'MB':>7}{'콜드s':>6}"
      f"{'최고C':>6}{'변화율':>7}  pre/infer/post p50")
for d in sys.argv[1:]:
    name = os.path.basename(d.rstrip("/"))
    f = os.path.join(d, "result.json")
    if not os.path.isfile(f):
        print(f"{name:<10} (결과 없음)")
        continue
    r = json.load(open(f))
    pm = [m["n"] for m in r["per_minute"] if m["minute"] >= 1]
    steady = sum(pm) / 60 / len(pm) if pm else nan
    L = r["latency_ms"]
    t = L.get("total") or {}
    seg = "/".join(str((L.get(k) or {}).get("p50")) for k in ("pre", "infer", "post"))
    clk = r.get("cpu_khz_min")
    print(f"{name:<10}{steady:8.1f}{r.get('throughput_per_s') or nan:8.1f}"
          f"{t.get('p50', nan):7.2f}{t.get('p99', nan):7.2f}{r.get('peak_rss_mb') or nan:7.1f}"
          f"{r.get('cold_start_s') or nan:6.2f}{r.get('temp_max_c') or nan:6.1f}"
          f"{r.get('latency_drift_last_over_first') or nan:7.3f}  {seg}"
          + ("" if clk and clk >= 2400000 else f"  클럭최저 {clk}")
          + ("" if not r.get("malformed_lines") else f"  형식오류 {r['malformed_lines']}")
          + ("" if r.get("child_exit_code") == 0 else f"  종료코드 {r.get('child_exit_code')}"))
