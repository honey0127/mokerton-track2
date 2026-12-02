#!/usr/bin/env python3
"""eval_val AP40 의 bootstrap 95% 구간 (보고서 7절, 인수인계 12-02 4-4 의 3).

scripts/kitti_eval.py 와 같은 엔진·같은 판정으로, 이미지 단위 복원 추출을 N번 반복해
Moderate AP40 (3클래스 평균·클래스별)의 분포를 낸다. 0번째 반복은 원래 표본이라
kitti_eval.py 점수와 같아야 한다 (같지 않으면 멈춘다).

  python scripts/kitti_bootstrap.py --gt data/kitti/training/label_2 \
      --pred ~/bench/eval_1201/pred_w4_r20 --split splits/eval_val.txt -n 1000 \
      --out eval/bootstrap_w4_r20.json

  # 두 예측 폴더의 차이 구간 (같은 재표본을 둘 다에 적용 → 짝지은 비교)
  python scripts/kitti_bootstrap.py ... --pred A폴더 --pred-b B폴더

시간: 1000장 평가 1회가 PC 에서 1~2초, Pi 5 에서 수 초. -j 로 병렬. 30분 측정 중에는 돌리지 않는다.
결과는 재현할 수 있게 --seed 를 기록한다(기본 0).
"""
from __future__ import annotations
import argparse, json, os, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import kitti_eval as K  # noqa: E402

CLS = K.CLASSES


def score(gt, dt):
    ret = K.E.eval_class(gt, dt, [0, 1, 2], [0, 1, 2], 0, K.MIN_OVERLAP)
    ap = K.E.get_mAP_R40(ret["precision"])[:, 1, 0]          # [class] Moderate
    return np.array([float(ap[0]), float(ap[1]), float(ap[2]), float(np.mean(ap))])


_G = {}


def _init(gt, dts):
    _G["gt"], _G["dts"] = gt, dts


def _rep(idx):
    gt = [_G["gt"][i] for i in idx]
    return [score(gt, [dt[i] for i in idx]) for dt in _G["dts"]]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gt", required=True)
    ap.add_argument("--pred", required=True)
    ap.add_argument("--pred-b", default=None, help="비교할 두 번째 예측 폴더 (선택)")
    ap.add_argument("--split", default="splits/eval_val.txt")
    ap.add_argument("-n", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("-j", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    ids = Path(a.split).read_text().split()
    gt = K.load_annos(a.gt, ids, "GT")
    dts = [K.load_annos(a.pred, ids, "예측")]
    if a.pred_b:
        dts.append(K.load_annos(a.pred_b, ids, "예측B"))

    # 0번: 원래 표본 — kitti_eval.evaluate 와 같아야 한다
    full = [score(gt, dt) for dt in dts]
    ref = K.evaluate(a.gt, a.pred, ids)
    want = [ref[f"{c}/Moderate"]["AP40"] for c in CLS] + [ref["mAP/Moderate"]]
    if not np.allclose(np.round(full[0], 2), want, atol=0.011):
        sys.exit(f"[중단] 원 표본 점수 {np.round(full[0], 2)} 가 kitti_eval {want} 와 다르다")

    rng = np.random.default_rng(a.seed)
    idxs = [rng.integers(0, len(ids), len(ids)) for _ in range(a.n)]
    t0 = time.time()
    with ProcessPoolExecutor(a.j, initializer=_init, initargs=(gt, dts)) as ex:
        reps = list(ex.map(_rep, idxs, chunksize=max(1, a.n // (a.j * 8))))
    dt_s = time.time() - t0

    names = [f"{c}/Moderate" for c in CLS] + ["mAP/Moderate"]
    out = {"split": a.split, "n_images": len(ids), "n_boot": a.n, "seed": a.seed,
           "pred": str(a.pred), "pred_b": a.pred_b, "seconds": round(dt_s, 1),
           "engine": "kitti_object_eval_python (official devkit port)", "results": {}}

    def summ(arr):
        lo, hi = np.percentile(arr, [2.5, 97.5])
        return {"lo95": round(float(lo), 2), "hi95": round(float(hi), 2),
                "sd": round(float(np.std(arr, ddof=1)), 2)}

    for k, nm in enumerate(names):
        r = {"point": round(float(full[0][k]), 2), **summ([rep[0][k] for rep in reps])}
        if a.pred_b:
            r["point_b"] = round(float(full[1][k]), 2)
            r["b"] = summ([rep[1][k] for rep in reps])
            diff = [rep[1][k] - rep[0][k] for rep in reps]
            r["b_minus_a"] = {"point": round(float(full[1][k] - full[0][k]), 2), **summ(diff)}
        out["results"][nm] = r

    print(f"bootstrap {a.n}회 ({dt_s:.0f}s, seed {a.seed}) — 이미지 {len(ids)}장, Moderate AP40")
    for nm, r in out["results"].items():
        line = f"  {nm:22s} {r['point']:6.2f}  95% [{r['lo95']:.2f}, {r['hi95']:.2f}]"
        if a.pred_b:
            d = r["b_minus_a"]
            line += f"   | B {r['point_b']:6.2f}  B−A {d['point']:+.2f} [{d['lo95']:+.2f}, {d['hi95']:+.2f}]"
        print(line)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(out, indent=1, ensure_ascii=False))
        print("->", a.out)


if __name__ == "__main__":
    main()
