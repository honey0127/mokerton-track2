#!/usr/bin/env python3
"""08_harness_run.py + NPU 배치 제출(--batch). 선언 시점 시스템(08)은 그대로 두려고 파일을 따로 만들었다.
--batch 1 이면 08 과 같은 경로로 돈다. --batch N 이면 NPU 스레드가 전처리된 프레임 N 장을 모아
run_async 한 번으로 제출한다 (HailoRT: set_batch_size(N), run_async([바인딩 N개])).

아래는 08 의 설명 그대로.
본선 하네스(t2bench.py)용 실행기. 07_board_pipeline.py 의 백엔드·디코드를 그대로 쓴다.

07 과 다른 점은 '측정 방식'뿐이다:
  - 끝없이 돈다 (하네스가 SIGTERM 을 보낼 때까지). 미리 올린 이미지 N 장을 순환한다.
  - 한 장을 끝낼 때마다 표준출력에 한 줄:  ITER total= pre= infer= post= [wait=]
    그 밖의 모든 출력은 표준오류로 보낸다 (하네스는 ITER 가 아닌 줄을 malformed 로 센다).
  - SIGTERM 을 받으면 요약을 표준오류에 남기고 끝낸다 (5초 안에 못 끝내면 강제 종료).

ITER 필드 (ms)
  total  한 장의 지연. 입력 시각 → NMS 끝.
         입력 시각 = serial/포화 pipeline: 프레임을 집어 든 시각 / --rate: 프레임이 도착할 예정 시각.
  pre    letterbox + BGR→RGB
  infer  serial: 동기 추론 / pipeline: NPU 제출 → 완료 (NPU 대기 포함)
  post   디코드 + NMS
  wait   total − (pre + infer + post). 스레드 사이 대기열에서 보낸 시간 (pipeline 만)

모드
  --mode serial     한 장씩 직렬 (07 의 ③). Σtotal ≈ 경과 시간.
  --mode pipeline   reader → NPU(run_async, 슬롯) → poster (07 의 ⑤). 여러 장이 겹쳐 처리되므로
                    Σtotal > 경과 시간이다 (하네스의 reported_time_over_elapsed 가 1 을 넘는다).
  --rate HZ         입력을 초당 HZ 장으로 제한 (카메라 모의). 0 이면 제한 없음(포화).
  --inflight N      시스템 안에 동시에 있는 프레임을 N 장으로 제한한다 (pipeline). 자리가 날 때까지
                    다음 프레임을 집어 들지 않는다 = 바쁠 때 카메라의 새 프레임을 기다렸다 받는 방식.
                    포화 입력에서는 자리가 난 뒤가 입력 시각이고, --rate 에서는 예정 시각이 그대로
                    입력 시각이라 기다린 시간도 지연에 들어간다.

정확도 검증 (하네스 없이 직접 실행):
  --once --dump DIR   split 의 이미지를 한 장씩 한 번만 처리하고 끝낸다. 장마다 DIR/<id>.txt 에
                      KITTI 형식 예측을 쓴다 → scripts/kitti_eval.py 로 채점. 보통 --conf 0.001 과 함께.

예 (보드):
  python3 -u hailo/08_harness_run.py --hef hailo/hef/D_640x192.hef --imgsz 640x192 \
      --images data/kitti/training/image_2 --split splits/holdout.txt --mode pipeline
PC 검증 (NPU 없이):
  python3 -u hailo/08_harness_run.py --backend fake --imgsz 640x192 --images <png 폴더> --split <목록>
"""
from __future__ import annotations
import argparse, contextlib, importlib.util, itertools, os, queue, signal, sys, threading, time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
T_PROC0 = time.perf_counter()
now = time.perf_counter


def log(*a):
    print(*a, file=sys.stderr, flush=True)


# 07 은 import 할 때와 백엔드를 만들 때 표준출력에 글을 쓴다 → 전부 표준오류로 돌린다
with contextlib.redirect_stdout(sys.stderr):
    _spec = importlib.util.spec_from_file_location("pipe07", HERE / "07_board_pipeline.py")
    p07 = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(p07)
from common import letterbox, decode_yolo, parse_imgsz  # noqa: E402  (07 이 scripts/ 를 path 에 넣었다)


class BatchHailoRT(p07.HailoRTBackend):
    """07 의 HailoRTBackend 와 같고 배치 크기만 다르다. 프레임 여러 장을 run_async 한 번으로 제출한다."""

    def __init__(self, hef, out_fmt="uint8", n_slots=8, batch=4, timeout_ms=10000):
        from hailo_platform import VDevice, FormatType
        self.timeout_ms = timeout_ms
        self.out_fmt = out_fmt
        self.vdevice = VDevice(VDevice.create_params())
        self.model = self.vdevice.create_infer_model(str(hef))
        self.model.set_batch_size(batch)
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
              " 슬롯:", n_slots, " 배치:", batch)

    def run_async_many(self, slots, xs, cb):
        bs = []
        for s, x in zip(slots, xs):
            b, _ = self.slots[s]
            b.input().set_buffer(x)
            bs.append(b)
        self.cfg.wait_for_async_ready(timeout_ms=self.timeout_ms, frames_count=len(bs))
        return self.cfg.run_async(bs, cb)


class FakeBackend:
    """PC 검증용. NPU 대신 정해진 시간만큼 기다린 뒤 임의의 UINT8 출력을 돌려준다.
    하네스 연동(ITER 형식, 종료, 메모리)만 확인하는 용도이고 속도·정확도 수치는 의미가 없다."""

    def __init__(self, W, H, nc, reg_max, strides, n_slots, infer_ms):
        self.infer_s = infer_ms / 1000.0
        rng = np.random.default_rng(0)
        self.shapes, self.qinfo, self.slots = {}, {}, []
        for s in strides:
            self.shapes[f"box{s}"] = (H // s, W // s, 4 * reg_max)
            self.shapes[f"cls{s}"] = (H // s, W // s, nc)
            self.qinfo[f"box{s}"] = (0.08, 100.0)
            self.qinfo[f"cls{s}"] = (0.12, 200.0)       # 대부분 칸이 conf 아래로 가도록
        for _ in range(n_slots):
            outs = {}
            for n, shp in self.shapes.items():
                hi = 256 if n.startswith("box") else 150
                a = rng.integers(0, hi, shp, dtype=np.uint8)
                if n.startswith("cls"):
                    flat = a.reshape(-1, shp[-1])
                    flat[rng.integers(0, len(flat), 6), 0] = 230   # 검출 몇 개
                outs[n] = a
            self.slots.append((None, outs))
        self._lock = threading.Lock()      # NPU 는 한 번에 하나씩 처리한다고 가정
        self._busy_until = 0.0
        self.batch_s, self.batch_n, self.extra_s = 0.0, 1, 0.0

    def run_sync(self, slot, x):
        time.sleep(self.infer_s)
        return self.slots[slot][1]

    def run_async(self, slot, x, cb):
        with self._lock:
            t = max(now(), self._busy_until) + self.infer_s
            self._busy_until = t
        threading.Timer(max(t - now(), 0) + self.extra_s, cb, args=(None,)).start()

    def run_async_many(self, slots, xs, cb):
        # 배치 한 묶음(batch_n 장)에 batch_s 초. 덜 찬 묶음은 장수에 비례.
        n = len(slots)
        dur = self.batch_s * n / self.batch_n if self.batch_s else self.infer_s * n
        with self._lock:
            t = max(now(), self._busy_until) + dur
            self._busy_until = t
        threading.Timer(max(t - now(), 0) + self.extra_s, cb, args=(None,)).start()

    def outputs(self, slot):
        return self.slots[slot][1]

    def close(self):
        pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hef", default=None)
    ap.add_argument("--images", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--imgsz", required=True, help="WxH, 예 1280x384")
    ap.add_argument("--mode", choices=["serial", "pipeline"], default="pipeline")
    ap.add_argument("--preload", type=int, default=200, help="메모리에 올려 순환할 이미지 장수")
    ap.add_argument("--rate", type=float, default=0.0, help="입력 속도 제한 (Hz). 0 = 제한 없음")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--iou", type=float, default=0.65)
    ap.add_argument("--nc", type=int, default=3)
    ap.add_argument("--reg-max", type=int, default=16)
    ap.add_argument("--out-fmt", choices=["uint8", "float32"], default="uint8")
    ap.add_argument("--decode", choices=["fast", "ref"], default="fast")
    ap.add_argument("--slots", type=int, default=4)
    ap.add_argument("--post-threads", type=int, default=2)
    ap.add_argument("--qdepth", type=int, default=0, help="전처리 대기열 길이. 0 = 슬롯×2 (07 과 같음)")
    ap.add_argument("--readers", type=int, default=1, help="읽기·전처리 스레드 수 (pipeline)")
    ap.add_argument("--inflight", type=int, default=0, help="동시 처리 프레임 상한 (pipeline). 0 = 제한 없음")
    ap.add_argument("--rgb", choices=["numpy", "cv2"], default="numpy",
                    help="BGR→RGB 방법. 결과 픽셀은 같다 (cv2.cvtColor 는 GIL 을 풀고 복사가 한 번)")
    ap.add_argument("--cv-threads", type=int, default=-1, help="cv2.setNumThreads 값. -1 = 그대로")
    ap.add_argument("--once", action="store_true", help="split 의 이미지를 한 번씩만 처리하고 끝낸다")
    ap.add_argument("--dump", default=None, help="장마다 KITTI 형식 예측을 쓸 폴더")
    ap.add_argument("--backend", choices=["hailort", "fake"], default="hailort")
    ap.add_argument("--fake-infer-ms", type=float, default=2.4)
    ap.add_argument("--fake-strides", default="8,16")
    ap.add_argument("--fake-extra-ms", type=float, default=0.0,
                    help="fake 백엔드: 프레임마다 더하는 고정 지연 (NPU 를 막지 않음. 전송 등 겹쳐 처리되는 구간)")
    ap.add_argument("--batch", type=int, default=1, help="NPU 배치 크기. 1 = 08 과 같음")
    ap.add_argument("--batch-wait-ms", type=float, default=2.0,
                    help="배치를 채우려고 기다리는 최대 시간. 지나면 모인 만큼만 제출")
    ap.add_argument("--fake-batch-ms", type=float, default=0.0,
                    help="fake 백엔드: 꽉 찬 배치 한 묶음의 처리 시간. 0 = fake-infer-ms × 장수")
    a = ap.parse_args()

    import cv2
    if a.cv_threads >= 0:
        cv2.setNumThreads(a.cv_threads)
    W, H = parse_imgsz(a.imgsz)
    pipeline = a.mode == "pipeline"
    B = max(a.batch, 1) if pipeline else 1
    n_slots = max(a.slots, B) if pipeline else 1

    stop = threading.Event()

    def on_term(sig, frm):
        stop.set()
    signal.signal(signal.SIGTERM, on_term)
    signal.signal(signal.SIGINT, on_term)

    # ---- 준비 (여기까지가 콜드 스타트에 들어간다) ----
    t0 = now()
    with contextlib.redirect_stdout(sys.stderr):
        if a.backend == "fake":
            be = FakeBackend(W, H, a.nc, a.reg_max, [int(s) for s in a.fake_strides.split(",")],
                             n_slots, a.fake_infer_ms)
            be.batch_s, be.batch_n = a.fake_batch_ms / 1000.0, B
            be.extra_s = a.fake_extra_ms / 1000.0
        else:
            if not a.hef:
                raise SystemExit("--hef 필요")
            if B > 1:
                be = BatchHailoRT(a.hef, a.out_fmt, n_slots=n_slots, batch=B)
            else:
                be = p07.HailoRTBackend(a.hef, a.out_fmt, n_slots=n_slots)
        layout = p07.make_layout(be.shapes, H, W, a.nc, a.reg_max)
    qinfo = be.qinfo
    t1 = now()
    ids = Path(a.split).read_text().split()[:a.preload]
    imgs = []
    for i in ids:
        im = cv2.imread(str(Path(a.images) / f"{i}.png"))
        if im is None:
            raise SystemExit(f"이미지 없음: {i}")
        imgs.append(im)
    t2 = now()
    N = len(imgs)
    dump_dir = Path(a.dump) if a.dump else None
    if dump_dir:
        dump_dir.mkdir(parents=True, exist_ok=True)
    log(f"[09] batch={B} wait={a.batch_wait_ms}ms " + f"mode={a.mode} rate={a.rate or '포화'} {W}x{H} out={a.out_fmt} decode={a.decode} "
        f"slots={n_slots} post={a.post_threads} readers={a.readers if pipeline else 1} "
        f"inflight={(a.inflight or '제한없음') if pipeline else 1} rgb={a.rgb} "
        f"cv_threads={cv2.getNumThreads()} preload={N}장 "
        f"({sum(x.nbytes for x in imgs) / 2**20:.0f}MB)")
    log(f"[08] 준비 시간: import {t0 - T_PROC0:.2f}s, 백엔드 {t1 - t0:.2f}s, 이미지 {t2 - t1:.2f}s")

    def prep(im):
        lb, r, px, py = letterbox(im, W, H)
        x = cv2.cvtColor(lb, cv2.COLOR_BGR2RGB) if a.rgb == "cv2" else np.ascontiguousarray(lb[:, :, ::-1])
        return x, (r, px, py, im.shape[0], im.shape[1])

    def post(outs, meta):
        if a.decode == "fast":
            p = p07.decode_fast(outs, layout, qinfo, a.conf, a.nc, a.reg_max)
        else:
            p = p07.decode_ref(outs, layout, qinfo, H, W, a.nc, a.reg_max)
        r, px, py, oh, ow = meta
        return decode_yolo(p[None], r, px, py, oh, ow, a.conf, a.iou)

    out_lock = threading.Lock()
    stat = {"n": 0, "det": 0, "late": 0}
    w = sys.stdout.write
    flush = sys.stdout.flush

    def save(k, dets):
        if dump_dir:
            ls = p07.kitti_lines(dets)
            (dump_dir / f"{ids[k % N]}.txt").write_text("\n".join(ls) + ("\n" if ls else ""))

    def emit(t_in, pre, infer, post_t, t_end, n_det):
        total = (t_end - t_in) * 1000
        pre, infer, post_t = pre * 1000, infer * 1000, post_t * 1000
        with out_lock:
            if pipeline:
                w(f"ITER total={total:.3f} pre={pre:.3f} infer={infer:.3f} post={post_t:.3f} "
                  f"wait={max(total - pre - infer - post_t, 0):.3f}\n")
            else:
                w(f"ITER total={total:.3f} pre={pre:.3f} infer={infer:.3f} post={post_t:.3f}\n")
            flush()
            stat["n"] += 1
            stat["det"] += n_det

    period = 1.0 / a.rate if a.rate > 0 else 0.0

    def next_input(k, t_run0):
        """k 번째 프레임의 입력 시각을 돌려준다. --rate 면 그 시각까지 기다린다."""
        if not period:
            return now()
        t_due = t_run0 + k * period
        d = t_due - now()
        if d > 0:
            if stop.wait(d):
                return None
        elif d < -period:
            stat["late"] += 1          # 처리가 입력 속도를 못 따라감 (지연에는 그대로 반영된다)
        return t_due

    errors = []
    t_run0 = now()
    if not pipeline:
        k = 0
        while not stop.is_set() and not (a.once and k >= N):
            t_in = next_input(k, t_run0)
            if t_in is None:
                break
            ta = now(); x, meta = prep(imgs[k % N]); tb = now()
            outs = be.run_sync(0, x); tc = now()
            dets = post(outs, meta); td = now()
            emit(t_in, tb - ta, tc - tb, td - tc, td, len(dets))
            save(k, dets)
            k += 1
    else:
        q_pre = queue.Queue(maxsize=max(a.qdepth or a.slots * 2, B))
        q_post = queue.Queue()
        free = queue.Queue()
        for s in range(n_slots):
            free.put(s)

        def put(q, item):
            while not stop.is_set():
                try:
                    q.put(item, timeout=0.2)
                    return True
                except queue.Full:
                    pass
            return False

        kctr = itertools.count()       # 여러 reader 가 프레임 번호를 나눠 가진다 (next 는 GIL 아래 원자적)
        cap = threading.Semaphore(a.inflight) if a.inflight > 0 else None

        def take_cap():
            """동시 처리 자리 하나를 얻는다. 멈춤 신호가 오면 False."""
            if cap is None:
                return True
            while not stop.is_set():
                if cap.acquire(timeout=0.2):
                    return True
            return False

        def reader():
            try:
                while not stop.is_set():
                    if not take_cap():
                        break
                    k = next(kctr)
                    if a.once and k >= N:
                        if cap is not None:
                            cap.release()
                        break
                    t_in = next_input(k, t_run0)
                    if t_in is None:
                        break
                    ta = now(); x, meta = prep(imgs[k % N]); tb = now()
                    if not put(q_pre, (x, meta, t_in, tb - ta, k)):
                        break
            except BaseException as e:            # noqa: BLE001
                errors.append(e); stop.set()

        def npu():
            wait_s = a.batch_wait_ms / 1000.0
            try:
                while not stop.is_set():
                    try:
                        items = [q_pre.get(timeout=0.2)]
                    except queue.Empty:
                        continue
                    if B > 1:                      # 배치를 채운다. 기한이 지나면 모인 만큼만.
                        t_dead = now() + wait_s
                        while len(items) < B:
                            d = t_dead - now()
                            try:
                                items.append(q_pre.get(timeout=d) if d > 0 else q_pre.get_nowait())
                            except queue.Empty:
                                break
                    ss = []
                    while len(ss) < len(items):
                        try:
                            ss.append(free.get(timeout=0.2))
                        except queue.Empty:
                            if stop.is_set():
                                return
                    t_sub = now()
                    if B == 1:
                        s, item = ss[0], items[0]

                        # HailoRT 5.1.1 은 콜백을 cb(completion_info=...) 키워드로 부른다
                        def cb(completion_info=None, s=s, item=item, t_sub=t_sub):
                            q_post.put((s, item, t_sub, now(), getattr(completion_info, "exception", None)))
                        be.run_async(s, item[0], cb)
                    else:
                        def cbm(completion_info=None, ss=ss, items=items, t_sub=t_sub):
                            t = now()
                            exc = getattr(completion_info, "exception", None)
                            for s, it in zip(ss, items):
                                q_post.put((s, it, t_sub, t, exc))
                        stat["batches"] = stat.get("batches", 0) + 1
                        stat["bframes"] = stat.get("bframes", 0) + len(items)
                        be.run_async_many(ss, [it[0] for it in items], cbm)
            except BaseException as e:            # noqa: BLE001
                errors.append(e); stop.set()

        def poster():
            try:
                while True:
                    try:
                        m = q_post.get(timeout=0.2)
                    except queue.Empty:
                        if stop.is_set():
                            return
                        continue
                    s, (x, meta, t_in, pre_t, k), t_sub, t_cb, exc = m
                    if exc:
                        raise RuntimeError(f"NPU 오류: {exc!r}")
                    td0 = now()
                    dets = post(be.outputs(s), meta)
                    td1 = now()
                    free.put(s)                    # 디코드가 슬롯 버퍼를 다 읽은 뒤에 반환
                    save(k, dets)                  # 파일을 다 쓴 뒤에 센다 → 마지막 장 저장 전에 끝나지 않게
                    emit(t_in, pre_t, t_cb - t_sub, td1 - td0, td1, len(dets))
                    if a.once and stat["n"] >= N:
                        stop.set()                 # 마지막 장까지 끝
                    if cap is not None:
                        cap.release()              # 결과를 낸 뒤 자리 반환
            except BaseException as e:            # noqa: BLE001
                errors.append(e); stop.set()

        ths = [threading.Thread(target=reader, daemon=True) for _ in range(max(a.readers, 1))]
        ths += [threading.Thread(target=npu, daemon=True)]
        ths += [threading.Thread(target=poster, daemon=True) for _ in range(a.post_threads)]
        for t in ths:
            t.start()
        while not stop.wait(0.2):
            pass
        for t in ths:
            t.join(timeout=1.5)

    # ---- 종료 ----
    el = now() - t_run0
    n = stat["n"]
    if stat.get("batches"):
        log(f"[09] 배치 {stat['batches']}회, 평균 {stat['bframes'] / stat['batches']:.2f}장/배치")
    log(f"[08] 종료: {n}장 / {el:.1f}s = {n / el if el else 0:.1f}/s, 장당 검출 {stat['det'] / max(n, 1):.1f}개"
        + (f", 입력 밀림 {stat['late']}회" if period else ""))
    if errors:
        log(f"[08] 오류: {errors[0]!r}")
    # 하네스는 SIGTERM 뒤 10초를 기다린다. HailoRT 정리가 멈추면 5초 뒤 강제로 끝낸다.
    code = 1 if errors else 0
    killer = threading.Timer(5.0, lambda: os._exit(code))
    killer.daemon = True
    killer.start()
    try:
        be.close()
    except Exception as e:                        # noqa: BLE001
        log(f"[08] 백엔드 정리 중 예외(무시): {e!r}")
    sys.stdout.flush()
    os._exit(code)


if __name__ == "__main__":
    main()
