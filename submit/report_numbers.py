#!/usr/bin/env python3
"""하네스 로그 폴더 → 보고서 1·5·6절 숫자와 6절 그림 (원본 로그는 읽기만 한다).

  python submit/report_numbers.py C:\\pi_logs\\D_cold_final  [--warm C:\\pi_logs\\D_warm_final] [--out report_fig]

출력
  - 화면: 보고서에 옮길 값 (1절 표, 5절 구간 p50/p99·동시 처리, 6절 온도·클럭·메모리·변화율, env 해시)
  - <out>/fig6_1_per_minute.png : 1분 단위 지연 p50·p99 + 그 분의 최고 온도 (result.json per_minute)
  - <out>/fig6_2_samples.png    : 1초 단위 온도·CPU 클럭·메모리(RSS) (samples.csv)
  - <out>/numbers.json          : 위 값 모음

samples.csv 에는 지연이 없다(하네스 0.9.2 기준 열: t_s, temp_max_c, cpu_khz, rss_kb, hwm_kb, load1, iters).
1분 단위 지연은 result.json 의 per_minute 에서만 나온다.
필요: Python 3 + matplotlib (그림만). 그림 없이 숫자만 보려면 --no-fig.
"""
from __future__ import annotations
import argparse, csv, json, sys
from pathlib import Path


def load(folder):
    f = Path(folder)
    res = json.loads((f / "result.json").read_text(encoding="utf-8"))
    env = json.loads((f / "env.json").read_text(encoding="utf-8")) if (f / "env.json").exists() else {}
    rows = []
    if (f / "samples.csv").exists():
        with open(f / "samples.csv", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                rows.append({k: (float(v) if v not in ("", None) else None) for k, v in r.items()})
    return res, env, rows


def fmt(v, nd=3):
    return "-" if v is None else (f"{v:.{nd}f}" if isinstance(v, float) else str(v))


def _med(v):
    v = sorted(v)
    return round(v[len(v) // 2] / 1024, 1) if v else None


def summarize(res, env, rows):
    lat = res.get("latency_ms") or {}
    pm = res.get("per_minute") or []
    thr_start = (env.get("probes", {}).get("throttled", {}) or {}).get("raw")
    thr_end = ((res.get("env_after") or {}).get("throttled") or {}).get("raw")
    rss = [r["rss_kb"] for r in rows if r.get("rss_kb")]
    out = {
        "harness_version": res.get("harness_version"), "label": res.get("label"),
        "wall_clock": env.get("wall_clock"), "uptime_at_start_s": env.get("uptime_s"),
        "iterations": res.get("iterations"), "elapsed_s": res.get("elapsed_s"),
        "throughput_per_s": res.get("throughput_per_s"),
        "p50_ms": (lat.get("total") or {}).get("p50"), "p99_ms": (lat.get("total") or {}).get("p99"),
        "segments_p50": {k: (lat.get(k) or {}).get("p50") for k in ("pre", "infer", "post")},
        "segments_p99": {k: (lat.get(k) or {}).get("p99") for k in ("pre", "infer", "post")},
        "avg_in_flight": res.get("avg_in_flight"),
        "segment_sum_over_total_p50": res.get("segment_sum_over_total_p50"),
        "cold_start_s": res.get("cold_start_s"),
        "peak_rss_mb": res.get("peak_rss_mb"), "peak_rss_sampled_mb": res.get("peak_rss_sampled_mb"),
        "peak_rss_direct_child_mb": res.get("peak_rss_direct_child_mb"), "proc_count_max": res.get("proc_count_max"),
        "rss_2nd_min_median_mb": _med([r["rss_kb"] for r in rows if r.get("rss_kb") and 60 <= r["t_s"] < 120]),
        "rss_last_min_median_mb": _med([r["rss_kb"] for r in rows if r.get("rss_kb") and r["t_s"] >= rows[-1]["t_s"] - 60]) if rows else None,
        "drift_excl_first_min": res.get("latency_drift_excl_first_min"),
        "drift_last_over_first": res.get("latency_drift_last_over_first"),
        "temp_start_c": res.get("temp_start_c"), "temp_max_c": res.get("temp_max_c"),
        "cpu_khz_min": res.get("cpu_khz_min"),
        "throttled_start": thr_start, "throttled_end": thr_end,
        "pcie_link_speed": env.get("pcie_link_speed"), "desktop_session": env.get("desktop_session"),
        "hashes": env.get("hashes"), "hailortcli_ver": (env.get("probes", {}).get("hailortcli_ver") or {}).get("raw"),
        "malformed_lines": res.get("malformed_lines"), "child_exit_code": res.get("child_exit_code"),
        "minutes": len(pm),
        "first_min_p50": pm[0]["p50"] if pm else None, "second_min_p50": pm[1]["p50"] if len(pm) > 1 else None,
        "last_min_p50": pm[-1]["p50"] if pm else None, "last_min_n": pm[-1]["n"] if pm else None,
    }
    if out["p50_ms"] and out["p99_ms"]:
        out["p99_over_p50"] = round(out["p99_ms"] / out["p50_ms"], 3)
    if out["throughput_per_s"] and out["p50_ms"]:
        out["little_inflight_at_p50"] = round(out["throughput_per_s"] * out["p50_ms"] / 1000, 2)
    return out


def figures(res, rows, odir, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = {f.name for f in matplotlib.font_manager.fontManager.ttflist}
    for fam in ("Malgun Gothic", "AppleGothic", "Apple SD Gothic Neo", "NanumGothic", "Noto Sans CJK KR",
                "Noto Sans KR", "Noto Serif CJK KR"):
        if fam in names:
            plt.rcParams["font.family"] = fam
            break
    plt.rcParams["axes.unicode_minus"] = False
    odir.mkdir(parents=True, exist_ok=True)

    pm = res.get("per_minute") or []
    m = [r["minute"] + 1 for r in pm]
    fig, ax = plt.subplots(figsize=(8, 3.6), dpi=150)
    ax.plot(m, [r["p50"] for r in pm], "-o", ms=3, color="#1f5fa8", label="p50")
    ax.plot(m, [r["p99"] for r in pm], "-o", ms=3, color="#d1495b", label="p99")
    ax.set_xlabel("경과 (분)"); ax.set_ylabel("지연 total (ms)")
    ax.set_ylim(0, max(r["p99"] for r in pm) * 1.25 if pm else 1)
    ax.grid(alpha=.3)
    ax2 = ax.twinx()
    tm = [r.get("temp_max") for r in pm]
    if any(t is not None for t in tm):
        ax2.plot(m, tm, "--", color="#e09f3e", label="최고 온도")
        ax2.set_ylabel("온도 (℃)")
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="lower right", fontsize=8)
    ax.set_title(f"{title} — 1분 단위 지연과 온도 (result.json per_minute)", fontsize=10)
    fig.tight_layout(); fig.savefig(odir / "fig6_1_per_minute.png"); plt.close(fig)

    if rows:
        t = [r["t_s"] / 60 for r in rows]
        fig, axs = plt.subplots(3, 1, figsize=(8, 5.4), dpi=150, sharex=True)
        axs[0].plot(t, [r["temp_max_c"] for r in rows], color="#e09f3e", lw=1); axs[0].set_ylabel("온도 ℃")
        axs[1].plot(t, [(r["cpu_khz"] or 0) / 1e6 for r in rows], color="#3c896d", lw=1); axs[1].set_ylabel("CPU GHz")
        axs[2].plot(t, [(r["rss_kb"] or 0) / 1024 for r in rows], color="#1f5fa8", lw=1, label="RSS")
        axs[2].plot(t, [(r["hwm_kb"] or 0) / 1024 for r in rows], color="#888", lw=1, ls="--", label="VmHWM")
        axs[2].set_ylabel("메모리 MB"); axs[2].set_xlabel("경과 (분)"); axs[2].legend(fontsize=8)
        for a in axs:
            a.grid(alpha=.3)
        axs[0].set_title(f"{title} — 1초 단위 온도·클럭·메모리 (samples.csv)", fontsize=10)
        fig.tight_layout(); fig.savefig(odir / "fig6_2_samples.png"); plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cold")
    ap.add_argument("--warm", default=None)
    ap.add_argument("--out", default="report_fig")
    ap.add_argument("--no-fig", action="store_true")
    a = ap.parse_args()
    res, env, rows = load(a.cold)
    s = summarize(res, env, rows)
    allv = {"cold": s}
    if a.warm:
        rw, ew, roww = load(a.warm)
        allv["warm"] = summarize(rw, ew, roww)

    for name, v in allv.items():
        print(f"===== {name}: {a.cold if name == 'cold' else a.warm}  (하네스 {v['harness_version']}, label={v['label']}, {v['wall_clock']})")
        print(f"[1절] 처리율 {v['throughput_per_s']} /s · p50 {v['p50_ms']} · p99 {v['p99_ms']} ms · 메모리 {v['peak_rss_mb']} MB · "
              f"콜드 {v['cold_start_s']} s · 변화율(첫 1분 제외) {v['drift_excl_first_min']} · throttled {v['throttled_start']} -> {v['throttled_end']}")
        print(f"[5절] 구간 p50 pre/infer/post = {v['segments_p50']} · p99 = {v['segments_p99']}")
        print(f"      avg_in_flight {v['avg_in_flight']} · 처리율×p50 {v.get('little_inflight_at_p50')} · p99/p50 {v.get('p99_over_p50')} · "
              f"구간합/total {v['segment_sum_over_total_p50']}")
        print(f"[6절] 온도 시작 {v['temp_start_c']} → 최고 {v['temp_max_c']} ℃ · 최저 클럭 {v['cpu_khz_min']} kHz · "
              f"첫 1분 p50 {v['first_min_p50']} · 둘째 {v['second_min_p50']} · 마지막 {v['last_min_p50']} (n={v['last_min_n']}) · "
              f"마지막÷처음 {v['drift_last_over_first']}")
        print(f"      메모리 VmHWM {v['peak_rss_mb']} · 표본 최대 {v['peak_rss_sampled_mb']} · RSS 중앙값 둘째 1분 {v['rss_2nd_min_median_mb']} → 마지막 1분 {v['rss_last_min_median_mb']} MB · "
              f"프로세스 {v['proc_count_max']}개")
        print(f"[검증] 해시 {v['hashes']} · PCIe {v['pcie_link_speed']} · 데스크톱 {v['desktop_session']} · 해석 못 한 줄 {v['malformed_lines']}")
        if v["minutes"] and v["last_min_n"] and v["minutes"] > 1:
            full = (res.get("per_minute") or [{}])[1].get("n") if name == "cold" else None
            if full and v["last_min_n"] < 0.5 * full:
                print(f"      [참고] 마지막 1분 구간이 {v['last_min_n']}회뿐이다(덜 찬 분). 변화율 해석 시 밝힐 것")
    odir = Path(a.out)
    odir.mkdir(parents=True, exist_ok=True)
    (odir / "numbers.json").write_text(json.dumps(allv, indent=1, ensure_ascii=False), encoding="utf-8")
    if not a.no_fig:
        figures(res, rows, odir, Path(a.cold).name)
        print(f"그림: {odir / 'fig6_1_per_minute.png'}, {odir / 'fig6_2_samples.png'}")


if __name__ == "__main__":
    main()
