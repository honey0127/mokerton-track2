#!/usr/bin/env python3
"""Pi 5 + Hailo-10H end-to-end 최적화판. 06_board_e2e.py 와 같은 검출 결과를 더 빠르게 낸다.

06 대비 바꾼 것 (각각 옵션으로 끌 수 있다 → 한 단계씩 켜며 ablation 표를 만든다):
  --out-fmt uint8   NPU 출력을 UINT8 로 받는다. HailoRT 가 Pi CPU 에서 출력 전체를 FLOAT32 로
                    바꾸던 일을 없애고, 디코드에 필요한 칸만 numpy 로 역양자화한다.
  --decode fast     클래스 logit 을 sigmoid 전에 conf 임계값(의 logit)으로 먼저 걸러, 남은 칸만
                    DFL 소프트맥스·sigmoid 를 계산한다. 결과는 decode_heads + decode_yolo 와 같다
                    (임계값 근처는 여유를 두고 남긴 뒤 decode_yolo 가 원래 기준으로 다시 거른다).
  --pipeline        읽기·전처리 / NPU(run_async, 슬롯 여러 개) / 디코드·NMS 를 스레드로 겹친다.
  --preload         이미지를 측정 전에 메모리에 올린다 → PNG 디코딩을 빼고 카메라 입력을 흉내 낸다.

정확도: --dump 결과를 kitti_eval.py 로 채점하거나, --check N 으로 앞 N 장에서
       06 과 같은 기준 디코드(FLOAT32 출력 + decode_heads)와 검출을 직접 비교한다.

예:
  # 06 과 같은 조건 (기준선)
  python3 hailo/07_board_pipeline.py --hef hailo/hef/B_1280x384.hef --imgsz 1280x384 \
      --images data/kitti/training/image_2 --split splits/holdout.txt \
      --out-fmt float32 --decode ref --no-pipeline
  # 전부 켬
  python3 hailo/07_board_pipeline.py --hef ... --imgsz 1280x384 --images ... --split ...
"""
from __future__ import annotations
import argparse, importlib.util, json, math, queue, sys, threading, time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO / "scripts"))
from common import CLASSES, letterbox, decode_yolo, parse_imgsz  # noqa: E402

_spec = importlib.util.spec_from_file_location("emu04", HERE / "04_emulate_eval.py")
_emu = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(_emu)
decode_heads_ref = _emu.decode_heads
softmax = getattr(_emu, "softmax", None)   # decode_heads 가 쓰는 것과 같은 함수 (수치 동일성)
if softmax is None:
    def softmax(x, axis=-1):
        e = np.exp(x - x.max(axis, keepdims=True))
        return e / e.sum(axis, keepdims=True)

now = time.perf_counter


# ----------------------------------------------------------------------------- 백엔드
class HailoRTBackend:
    """InferModel API. 슬롯(바인딩 + 출력 버퍼) 여러 개를 만들어 run_async 로 겹쳐 보낸다."""

    def __init__(self, hef, out_fmt="uint8", n_slots=4, timeout_ms=10000):
        from hailo_platform import VDevice, FormatType
        self.timeout_ms = timeout_ms
        self.out_fmt = out_fmt
        self.vdevice = VDevice(VDevice.create_params())
        self.model = self.vdevice.create_infer_model(str(hef))
        self.model.set_batch_size(1)
        self.model.input().set_format_type(FormatType.UINT8)
        ft = FormatType.UINT8 if out_fmt == "uint8" else FormatType.FLOAT32
        dt = np.uint8 if out_fmt == "uint8" else np.float32
        self.names = [o.name for o in self.model.outputs]
        for o in self.model.outputs:
            o.set_format_type(ft)
        self.shapes = {n: tuple(self.model.output(n).shape) for n in self.names}
        self._cm = self.model.configure()
        self.cfg = self._cm.__enter__()
        self.slots = []
        for _ in range(n_slots):
            b = self.cfg.create_bindings()
            outs = {}
            for n in self.names:
                buf = np.empty(self.shapes[n], dtype=dt)
                b.output(n).set_buffer(buf)
                outs[n] = buf
            self.slots.append((b, outs))
        self.qinfo = self._quant_info(hef) if out_fmt == "uint8" else {}
        print("  입력:", tuple(self.model.input().shape), " 출력:", self.shapes, " 형식:", out_fmt,
              " 슬롯:", n_slots)
        if self.qinfo:
            print("  역양자화(scale, zp):", {n: (round(s, 6), z) for n, (s, z) in self.qinfo.items()})

    def _quant_info(self, hef):
        """출력별 (scale, zero_point). InferModel 쪽이 없으면 HEF vstream 정보에서 읽는다."""
        q = {}
        try:
            for n in self.names:
                qi = self.model.output(n).quant_infos[0]
                q[n] = (float(qi.qp_scale), float(qi.qp_zp))
            return q
        except Exception:
            pass
        from hailo_platform import HEF
        for info in HEF(str(hef)).get_output_vstream_infos():
            if info.name in self.names:
                q[info.name] = (float(info.quant_info.qp_scale), float(info.quant_info.qp_zp))
        missing = set(self.names) - set(q)
        if missing:
            raise SystemExit(f"양자화 정보를 못 찾음: {missing} — --out-fmt float32 로 실행")
        return q

    def run_sync(self, slot, x):
        b, outs = self.slots[slot]
        b.input().set_buffer(x)
        self.cfg.run([b], self.timeout_ms)
        return outs

    def run_async(self, slot, x, cb):
        b, _ = self.slots[slot]
        b.input().set_buffer(x)
        self.cfg.wait_for_async_ready(timeout_ms=self.timeout_ms)
        return self.cfg.run_async([b], cb)

    def outputs(self, slot):
        return self.slots[slot][1]

    def close(self):
        try:
            self.cfg.wait_for_async_ready(timeout_ms=self.timeout_ms)
        except Exception:
            pass
        self._cm.__exit__(None, None, None)
        self.vdevice.release()


# ----------------------------------------------------------------------------- 디코드
def make_layout(shapes, in_h, in_w, nc, reg_max):
    """[(stride, box_name, cls_name, h, w), ...] stride 오름차순 (decode_heads 와 같은 앵커 순서)."""
    by = {}
    for n, shp in shapes.items():
        h, w, c = shp[-3:]
        s = in_h // h
        if in_w // w != s:
            raise SystemExit(f"출력 {shp} 의 stride 판정 불가")
        slot = by.setdefault(s, {"h": h, "w": w})
        if c == 4 * reg_max:
            slot["box"] = n
        elif c == nc:
            slot["cls"] = n
        else:
            raise SystemExit(f"채널 {c} 는 box/cls 가 아니다")
    return [(s, by[s]["box"], by[s]["cls"], by[s]["h"], by[s]["w"]) for s in sorted(by)]


def dequant(a, q):
    if q is None:
        return a.astype(np.float32)
    s, z = q
    return (a.astype(np.float32) - np.float32(z)) * np.float32(s)


def decode_ref(outs, layout, qinfo, in_h, in_w, nc, reg_max):
    """06 과 같은 경로: 출력 전체를 float 로 만든 뒤 decode_heads."""
    arrs = []
    for _, bn, cn, h, w in layout:
        arrs.append(dequant(outs[bn], qinfo.get(bn)).reshape(h, w, 4 * reg_max))
        arrs.append(dequant(outs[cn], qinfo.get(cn)).reshape(h, w, nc))
    return decode_heads_ref(arrs, in_h, in_w, nc, reg_max)


def decode_fast(outs, layout, qinfo, conf, nc, reg_max, margin=0.05):
    """conf 를 넘을 수 있는 칸만 골라 decode_heads 와 같은 계산을 한다. 반환 (4+nc, K)."""
    conf = min(max(conf, 1e-7), 1 - 1e-7)
    lthr = math.log(conf / (1 - conf)) - margin            # logit 공간 임계값 (여유 포함)
    proj = np.arange(reg_max, dtype=np.float32)
    cols = []
    for s, bn, cn, h, w in layout:
        c = outs[cn].reshape(h * w, nc)
        qc = qinfo.get(cn)
        if qc is None:
            idx = np.flatnonzero(c.max(1) > lthr)
        else:
            sc, zp = qc
            idx = np.flatnonzero(c.max(1).astype(np.float32) > zp + lthr / sc)
        if idx.size == 0:
            continue
        cls = 1.0 / (1.0 + np.exp(-dequant(c[idx], qc)))                  # (k, nc)
        b = dequant(outs[bn].reshape(h * w, 4 * reg_max)[idx], qinfo.get(bn))
        ltrb = softmax(b.reshape(-1, 4, reg_max), -1) @ proj             # (k, 4)
        ax = (idx % w) + 0.5
        ay = (idx // w) + 0.5
        x1, y1 = ax - ltrb[:, 0], ay - ltrb[:, 1]
        x2, y2 = ax + ltrb[:, 2], ay + ltrb[:, 3]
        xywh = np.stack([(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1], 0) * s
        cols.append(np.concatenate([xywh, cls.T], 0))
    p = np.concatenate(cols, 1) if cols else np.zeros((4 + nc, 0))
    if p.shape[1] < 4 + nc + 1:      # decode_yolo 는 행<열 이 아니면 전치한다 → 점수 0 칸으로 채운다
        p = np.concatenate([p, np.zeros((4 + nc, 4 + nc + 1 - p.shape[1]), p.dtype)], 1)
    return p


def kitti_lines(dets):
    return [f"{CLASSES[c]} -1 -1 -10 {x1:.2f} {y1:.2f} {x2:.2f} {y2:.2f} "
            f"-1000 -1000 -1000 -1000 -1000 -1000 -10 {s:.6f}"
            for c, s, x1, y1, x2, y2 in dets if c < len(CLASSES)]


def pct(a, q):
    return float(np.percentile(a, q)) if len(a) else float("nan")


# ----------------------------------------------------------------------------- 실행
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hef", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--imgsz", required=True, help="WxH, 예 1280x384")
    ap.add_argument("-n", type=int, default=200)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--iou", type=float, default=0.65)
    ap.add_argument("--nc", type=int, default=3)
    ap.add_argument("--reg-max", type=int, default=16)
    ap.add_argument("--out-fmt", choices=["uint8", "float32"], default="uint8")
    ap.add_argument("--decode", choices=["fast", "ref"], default="fast")
    ap.add_argument("--pipeline", dest="pipeline", action="store_true", default=True)
    ap.add_argument("--no-pipeline", dest="pipeline", action="store_false")
    ap.add_argument("--slots", type=int, default=4, help="동시에 NPU 에 올려 두는 프레임 수")
    ap.add_argument("--post-threads", type=int, default=2)
    ap.add_argument("--preload", action="store_true")
    ap.add_argument("--check", type=int, default=0, help="앞 N 장에서 기준 디코드와 검출 비교 (직렬 모드)")
    ap.add_argument("--dump", default=None)
    ap.add_argument("--json", default=None)
    a = ap.parse_args()

    import cv2
    W, H = parse_imgsz(a.imgsz)
    ids = Path(a.split).read_text().split()[:a.n]
    seq = ids[:min(a.warmup, len(ids))] + ids
    n_meas = len(ids)
    be = HailoRTBackend(a.hef, a.out_fmt, n_slots=a.slots if a.pipeline else 1)
    layout = make_layout(be.shapes, H, W, a.nc, a.reg_max)
    qinfo = be.qinfo
    out_dir = Path(a.dump) if a.dump else None
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)

    cache = {}
    if a.preload:
        for i in dict.fromkeys(seq):
            cache[i] = cv2.imread(str(Path(a.images) / f"{i}.png"))

    def load(i):
        im = cache.get(i)
        if im is None:
            im = cv2.imread(str(Path(a.images) / f"{i}.png"))
            if im is None:
                raise SystemExit(f"이미지 없음: {i}")
        return im

    def prep(im):
        lb, r, px, py = letterbox(im, W, H)
        return np.ascontiguousarray(lb[:, :, ::-1]), (r, px, py, im.shape[0], im.shape[1])

    def post(outs, meta):
        if a.decode == "fast":
            p = decode_fast(outs, layout, qinfo, a.conf, a.nc, a.reg_max)
        else:
            p = decode_ref(outs, layout, qinfo, H, W, a.nc, a.reg_max)
        return p

    stages = ("read", "pre", "infer", "decode", "nms")
    rec = {}                       # k -> dict(stage times, t_start, t_end, n_det)
    lock = threading.Lock()
    max_diff, check_fail = 0.0, 0

    def finish(k, i, meta, p, t_dec_end, times):
        r, px, py, oh, ow = meta
        dets = decode_yolo(p[None], r, px, py, oh, ow, a.conf, a.iou)
        t_end = now()
        times["nms"] = t_end - t_dec_end
        times["t_end"] = t_end
        times["n_det"] = len(dets)
        if out_dir and k >= a.warmup:
            ls = kitti_lines(dets)
            (out_dir / f"{i}.txt").write_text("\n".join(ls) + ("\n" if ls else ""))
        with lock:
            rec[k] = times
        return dets

    t_wall0 = now()
    if not a.pipeline:
        for k, i in enumerate(seq):
            t0 = now(); im = load(i); t1 = now(); x, meta = prep(im); t2 = now()
            outs = be.run_sync(0, x); t3 = now()
            p = post(outs, meta); t4 = now()
            times = {"t_start": t0, "read": t1 - t0, "pre": t2 - t1, "infer": t3 - t2, "decode": t4 - t3}
            dets = finish(k, i, meta, p, t4, times)
            if a.check and k >= a.warmup and k - a.warmup < a.check:
                pr = decode_ref(outs, layout, qinfo, H, W, a.nc, a.reg_max)
                r, px, py, oh, ow = meta
                ref = decode_yolo(pr[None], r, px, py, oh, ow, a.conf, a.iou)
                if len(ref) != len(dets) or any(x[0] != y[0] for x, y in zip(ref, dets)):
                    check_fail += 1
                else:
                    for x_, y_ in zip(ref, dets):
                        max_diff = max(max_diff, float(np.max(np.abs(np.array(x_[1:]) - np.array(y_[1:])))))
    else:
        q_pre = queue.Queue(maxsize=a.slots * 2)
        q_post = queue.Queue()
        free = queue.Queue()
        for s in range(a.slots):
            free.put(s)
        errors = []

        def reader():
            try:
                for k, i in enumerate(seq):
                    t0 = now(); im = load(i); t1 = now(); x, meta = prep(im); t2 = now()
                    q_pre.put((k, i, x, meta, {"t_start": t0, "read": t1 - t0, "pre": t2 - t1}))
            except BaseException as e:            # noqa: BLE001
                errors.append(e)
            q_pre.put(None)

        def npu():
            try:
                while True:
                    item = q_pre.get()
                    if item is None:
                        break
                    s = free.get()
                    t_sub = now()

                    def cb(completion_info, s=s, item=item, t_sub=t_sub):
                        q_post.put((s, item, t_sub, now(), getattr(completion_info, "exception", None)))
                    be.run_async(s, item[2], cb)
            except BaseException as e:            # noqa: BLE001
                errors.append(e)
                for _ in range(a.post_threads):
                    q_post.put(None)

        done = threading.Event()

        def poster():
            while True:
                m = q_post.get()
                if m is None:
                    return
                s, (k, i, x, meta, times), t_sub, t_cb, exc = m
                if exc:
                    errors.append(exc); done.set(); return
                times["infer"] = t_cb - t_sub          # 제출 → 완료 (NPU 대기열 포함)
                t_d0 = now()
                p = post(be.outputs(s), meta)          # 슬롯 버퍼에서 필요한 칸을 복사해 온다
                free.put(s)                            # 버퍼를 다 읽었으니 슬롯 반환
                t_d1 = now()
                times["decode"] = t_d1 - t_d0
                finish(k, i, meta, p, t_d1, times)
                with lock:
                    if len(rec) == len(seq):
                        done.set()

        ths = [threading.Thread(target=reader, daemon=True), threading.Thread(target=npu, daemon=True)]
        ths += [threading.Thread(target=poster, daemon=True) for _ in range(a.post_threads)]
        for t in ths:
            t.start()
        while not done.wait(0.5):
            if errors:
                break
        for _ in range(a.post_threads):
            q_post.put(None)
        if errors:
            be.close()
            raise SystemExit(f"파이프라인 오류: {errors[0]!r}")
    be.close()

    meas = [rec[k] for k in sorted(rec) if k >= a.warmup or a.warmup == 0]
    t_first = min(m["t_start"] for m in meas)
    t_last = max(m["t_end"] for m in meas)
    fps = len(meas) / (t_last - t_first)
    lat = np.array([(m["t_end"] - m["t_start"]) * 1000 for m in meas])
    st = {s: np.array([m[s] * 1000 for m in meas]) for s in stages}
    n_det = sum(m["n_det"] for m in meas)

    mode = (f"out={a.out_fmt} decode={a.decode} "
            f"{'pipeline(slots=%d, post=%d)' % (a.slots, a.post_threads) if a.pipeline else 'serial'}"
            f"{' preload' if a.preload else ''}")
    print(f"\n[07] {Path(a.hef).name}  {W}x{H}  {len(meas)}장 (warmup {a.warmup} 제외)  conf={a.conf}")
    print(f"     {mode}")
    print(f"{'구간':<8}{'mean':>9}{'p50':>9}{'p99':>9}  ms")
    for s in stages:
        v = st[s]
        print(f"{s:<8}{v.mean():9.2f}{pct(v, 50):9.2f}{pct(v, 99):9.2f}")
    print(f"{'latency':<8}{lat.mean():9.2f}{pct(lat, 50):9.2f}{pct(lat, 99):9.2f}   (한 장: 읽기 시작 → NMS 끝)")
    print(f"처리량: {fps:.1f} FPS   장당 검출 {n_det / max(len(meas), 1):.1f}개")
    if a.pipeline:
        print("  * pipeline 의 infer 는 제출→완료 시간이라 NPU 대기열 시간이 들어간다. 구간 합 ≠ 1/처리량")
    if a.check:
        print(f"check: 앞 {a.check}장 기준 디코드와 비교 → 개수/클래스 불일치 {check_fail}장, "
              f"점수·좌표 최대 차이 {max_diff:.2e}")
    if a.json:
        out = {"script": "07", "model": Path(a.hef).name, "imgsz": f"{W}x{H}", "n": len(meas),
               "conf": a.conf, "out_fmt": a.out_fmt, "decode": a.decode, "pipeline": a.pipeline,
               "slots": a.slots, "post_threads": a.post_threads, "preload": a.preload,
               "fps": round(fps, 2), "lat_mean": round(float(lat.mean()), 3),
               "lat_p50": round(pct(lat, 50), 3), "lat_p99": round(pct(lat, 99), 3),
               **{f"{s}_mean": round(float(st[s].mean()), 3) for s in stages},
               "n_det_per_img": round(n_det / max(len(meas), 1), 2),
               "ts": time.strftime("%Y-%m-%dT%H:%M:%S")}
        Path(a.json).parent.mkdir(parents=True, exist_ok=True)
        Path(a.json).write_text(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
