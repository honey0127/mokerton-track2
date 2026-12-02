#!/usr/bin/env python3
"""운영진 결과보고서 양식(form.docx)에 IBIZAGO 본선 내용을 채운다.

  python fill_report.py --form <양식.docx> --variant int8|w4 [--numbers report_fig/numbers.json] [--fig-dir report_fig]
                        [--ap-c025 "평균 Car Ped Cyc"] [--out 파일.docx]

--variant   최종 HEF. int8 = D_640x192_perfmax.hef (선언서 2절 그대로), w4 = D_640x192_w4_r20_perfmax.hef (INT4 혼합)
--numbers   submit/report_numbers.py 가 만든 numbers.json (최종 콜드 30분 [+웜]). 없으면:
              w4  → 12-01 공식 로그(D_cold_final) 값을 쓴다
              int8 → 30분 로그가 없으므로 노란 【】 칸으로 둔다
--fig-dir   fig6_1_per_minute.png / fig6_2_samples.png 가 있으면 6절에 넣는다
노란 형광 【...】 = 아직 채울 칸.
"""
import argparse, copy, json, re
from pathlib import Path
import docx
from docx.shared import Pt, Cm
from docx.enum.text import WD_COLOR_INDEX
from docx.text.paragraph import Paragraph

ap = argparse.ArgumentParser()
ap.add_argument("--variant", choices=["int8", "w4"], required=True)
ap.add_argument("--numbers")
ap.add_argument("--fig-dir")
ap.add_argument("--ap-c025", help='최종 HEF conf 0.25 AP: "평균 Car Ped Cyc"')
ap.add_argument("--form", required=True, help="운영진 결과보고서 양식 docx (저장소에 넣지 않음)")
ap.add_argument("--out")
ap.add_argument("--date", default="【 】", help="제출일 (일)")
A = ap.parse_args()
V = A.variant
W4 = V == "w4"

# ============================================================ 사실 (출처: 12-01 인수인계 19:00판, 선언서 제출본)
GOAL = dict(tp=450, p50=9.0, p99=11.1, mem=160, cold=2.0, drift=1.02, ap=87.4, ped=77.0)
DECL = "472.4 /s · 10.20 / 12.60 ms · 242.2 MB · 3.76 s · 0.9999 · 88.36 / 80.33"
FP32 = 90.13
HEF = {
    "int8": dict(file="D_640x192_perfmax.hef", sha="da393c4f…", npu=499.89, runmd5="8f6b9b48…",
                 ap=(88.59, 97.00, 81.91, 86.87), c025=(86.14, 96.84, 78.01, 83.56), pred="pred_cv5"),
    "w4": dict(file="D_640x192_w4_r20_perfmax.hef", sha="77608c62…", npu=499.75, runmd5="0f9f2af4…",
               ap=(89.22, 97.86, 82.49, 87.30), c025=None, pred="pred_w4_r20"),
}[V]
if A.ap_c025:
    HEF["c025"] = tuple(float(x) for x in A.ap_c025.split())

# 30분 로그 값
LOG = None
if A.numbers:
    LOG = json.loads(Path(A.numbers).read_text(encoding="utf-8"))["cold"]
    LOGNAME = "D_cold_final_int8" if not W4 else "D_cold_final"
    if LOG.get("wall_clock"):
        LOGDATE = str(LOG["wall_clock"])[:10]
    else:
        LOGDATE = "【측정일】"
elif W4:
    LOG = dict(throughput_per_s=484.78, p50_ms=8.074, p99_ms=10.115, peak_rss_mb=139.1, cold_start_s=1.555,
               drift_excl_first_min=1.0001, temp_max_c=61.7, throttled_end="0x0", iterations=872616)
    LOGNAME, LOGDATE = "D_cold_final", "2026-12-01"
else:
    LOGNAME, LOGDATE = "D_cold_final_int8", "【측정일】"


def g(key, nd=None, unit=""):
    """로그 값 또는 노란 칸."""
    v = (LOG or {}).get(key)
    if v is None:
        lab = dict(throughput_per_s="처리율", p50_ms="p50", p99_ms="p99", peak_rss_mb="메모리", cold_start_s="콜드 스타트",
                   drift_excl_first_min="변화율", temp_max_c="최고 온도", temp_start_c="시작 온도", cpu_khz_min="최저 클럭",
                   drift_last_over_first="마지막÷처음").get(key, key)
        return f"【{'INT8 30분 ' if not (W4 or A.numbers) else ''}{lab}】"
    if nd is not None and isinstance(v, (int, float)):
        return f"{v:.{nd}f}{unit}"
    return f"{v}{unit}"


def num(key):
    v = (LOG or {}).get(key)
    return v if isinstance(v, (int, float)) else None


def pct(key, goal, lower_better):
    v = num(key)
    if v is None:
        return "【 】%"
    r = (1 - v / goal) if lower_better else (v / goal - 1)
    return f"{'−' if lower_better else '+'}{abs(r) * 100:.1f}%"


APv = HEF["ap"]
c025 = HEF["c025"]
c025_txt = (f"{c025[0]:.2f} — Car {c025[1]:.2f} / Pedestrian {c025[2]:.2f} / Cyclist {c025[3]:.2f}" if c025
            else "【 】 (참고: INT8 86.14 / Pedestrian 78.01)")

# ============================================================ 문서 도구
d = docx.Document(A.form)
P = {i: Paragraph(el, d._body) for i, el in enumerate(list(d.element.body.iterchildren())) if el.tag.endswith('}p')}
T = d.tables
TEMPLATE_P = copy.deepcopy(P[3]._p)
W = '{http://schemas.openxmlformats.org/wordprocessingml/2006/main}'
for r in TEMPLATE_P.findall(W + 'r'):
    TEMPLATE_P.remove(r)


def add_runs(par, text, bold=False, size=None):
    for piece in re.split(r'(【[^】]*】)', text):
        if not piece:
            continue
        r = par.add_run(piece)
        r.bold = bold
        if size:
            r.font.size = Pt(size)
        if piece.startswith('【'):
            r.font.highlight_color = WD_COLOR_INDEX.YELLOW
    return par


def insert_after(anchor_el, lines):
    cur = anchor_el
    for item in lines:
        np_ = copy.deepcopy(TEMPLATE_P)
        cur.addnext(np_)
        par = Paragraph(np_, d._body)
        if isinstance(item, tuple) and item[0] == "__img__":
            par.add_run().add_picture(item[1], width=Cm(15.5))
        else:
            text, bold = item
            add_runs(par, text, bold=bold)
        cur = np_
    return cur


def set_cell(cell, text, bold=False):
    lines = text.split('\n')
    p0 = cell.paragraphs[0]
    size = None
    for r in p0.runs:
        if r.font.size:
            size = r.font.size.pt
    for r in list(p0.runs):
        r._r.getparent().remove(r._r)
    add_runs(p0, lines[0], bold=bold, size=size)
    for ln in lines[1:]:
        np_ = copy.deepcopy(p0._p)
        for r in np_.findall(W + 'r'):
            np_.remove(r)
        cell._tc.append(np_)
        add_runs(Paragraph(np_, cell), ln, bold=bold, size=size)


def remove(par):
    par._p.getparent().remove(par._p)


# ============================================================ 머리
_full = ''.join(r.text for r in P[1].runs)
for i, r in enumerate(P[1].runs):
    r.text = _full.replace('최종 결과보고서 양식', '최종 결과보고서 — IBIZAGO') if i == 0 else ''
src = (f"수치는 {LOGNAME} 로그(numbers.json)에서 자동으로 옮겼다." if A.numbers else
       "수치는 12-01 인수인계 문서와 선언서 제출본에서 옮겼다." if W4 else
       "INT8 30분 로그가 아직 없어 1·5·6절 측정값은 빈칸이다. 품질·NPU 단독 값은 12-01 인수인계 문서에서 옮겼다.")
insert_after(P[2]._p, [(f"【초안 · Claude 작성 · 최종 HEF = {'INT4 혼합(w4_r20)' if W4 else 'INT8'}판. {src} "
                        f"노란 칸은 측정값·팀 결정이 들어갈 자리다. 제출 전에 이 문단을 지운다.】", False)])

# ============================================================ 팀 정보
t = T[0]
set_cell(t.rows[0].cells[2], 'IBIZAGO')
set_cell(t.rows[0].cells[6], '☑ 지정주제　□ 자유주제')
set_cell(t.rows[1].cells[2], f'2026년　12월　{A.date}일')
set_cell(t.rows[1].cells[6], '【시스템 명】')
rows = [('이태헌 【팀장 확인】', '2023016684', 'dlxogjs4326@naver.com'),
        ('노경민', '2023023534', '【 】'),
        ('손현욱', '2023024726', '【 】')]
for ri, (n, s, c) in zip((3, 4, 5), rows):
    set_cell(t.rows[ri].cells[1], n); set_cell(t.rows[ri].cells[3], s); set_cell(t.rows[ri].cells[5], c)

# ============================================================ 1. 요약
thr = (LOG or {}).get("throttled_end")
vals = [
    ('450 이상', g("throughput_per_s", 2)),
    ('9.0 이하', g("p50_ms", 3)),
    ('11.1 이하', g("p99_ms", 3)),
    ('160 이하', g("peak_rss_mb", 1)),
    ('2.0 이하', g("cold_start_s", 3)),
    ('1.02 이하 (첫 1분 제외)\n30분간 스로틀링 0회', f'{g("drift_excl_first_min", 4)}\nthrottled={thr if thr else "【 】"}, 최고 {g("temp_max_c", 1, " ℃")}'),
    ('eval_val AP40 평균 87.4 이상\nPedestrian 77.0 이상', f'평균 {APv[0]:.2f}\nPedestrian {APv[2]:.2f}'),
]


def met(i):
    keys = ["throughput_per_s", "p50_ms", "p99_ms", "peak_rss_mb", "cold_start_s", "drift_excl_first_min"]
    if i == 6:
        return '☑'
    v = num(keys[i])
    if v is None:
        return '【 】'
    goal = [GOAL["tp"], GOAL["p50"], GOAL["p99"], GOAL["mem"], GOAL["cold"], GOAL["drift"]][i]
    ok = v >= goal if i == 0 else v <= goal
    if i == 5 and thr not in (None, "0x0"):
        ok = False
    return '☑' if ok else '☐ 미달'


t = T[3]
for ri, (goal, res) in enumerate(vals, start=1):
    set_cell(t.rows[ri].cells[1], goal)
    set_cell(t.rows[ri].cells[2], res)
    set_cell(t.rows[ri].cells[3], met(ri - 1))
it = num("iterations")
insert_after(P[16]._p, [
    (f'결과는 logs/{LOGNAME}/result.json (하네스 0.9.2, {LOGDATE}, 재부팅 2분 뒤 콜드 시작, 30분, '
     f'{f"{int(it):,}회 처리" if it else "【처리 횟수】"})에서 옮겼다. '
     f'품질은 같은 HEF·같은 실행 코드로 30분 구간 밖에서 eval_val 1000장을 한 번씩 통과시켜 얻은 값이다(conf 0.001, 선언서 7절). '
     f'선언 현재값(11-28)은 {DECL} 이었다.', False)])
remove(P[16])

# ============================================================ 2. 시스템 구성
hashes = (LOG or {}).get("hashes") or {}
run_sha = hashes.get("run.sh")
hef_sha = hashes.get(HEF["file"])
sys_lines = [
    ('시나리오', True),
    ('자율주행 차량의 카메라 15대(각 30Hz)를 Raspberry Pi 5 + Hailo-10H 한 대로 처리하는 실시간 인지 노드다(선언서 2·4절). '
     '카메라를 모의하기 위해 KITTI 2D Object 이미지(1242×375) 50장을 시작할 때 디코드해 원본 프레임 그대로 메모리에 올리고(약 67MB), 대기 없이 순환 공급한다. '
     '같은 프레임이 다시 들어와도 결과나 전처리 텐서를 재사용하지 않고 매번 파이프라인 전체를 거친다(0.9.2 공지의 재사용 금지 기준).', False),
    ('모델', True),
    ('YOLO11n에서 P5 검출 헤드를 제거하고 KITTI 3클래스(Car·Pedestrian·Cyclist)로 재학습한 모델(파라미터 1.845M, 예선 D). 입력 640×192 RGB uint8, '
     '출력은 stride 8·16의 박스(64채널, DFL 분포)와 클래스(3채널) 텐서 4개다.', False),
    ('런타임과 데이터 경로', True),
    ('① 메모리의 원본 프레임을 꺼낸다(total 시작) → ② 전처리 스레드: letterbox 640×192 + BGR→RGB (OpenCV 5.1.0 헤드리스) → '
     '③ NPU: HailoRT 5.1.1 InferModel.run_async 비동기 제출, 동시 처리 상한 4장. 정규화(÷255)와 모든 합성곱은 HEF 안에서 수행 → '
     '④ 후처리 스레드 2개: 박스 디코드(DFL)·시그모이드·NMS(conf 0.25, IoU 0.65)를 Pi CPU에서 수행 → ⑤ ITER 줄 출력(total 끝). '
     'total은 대기 시간을 포함하며, 파이프라인 깊이 4는 측정 내내 고정이다.', False),
    (f'HEF는 DFC 5.4.0으로 컴파일했다(compiler_optimization_level=max). 최종 HEF: bench/{HEF["file"]} '
     f'({"INT4 혼합" if W4 else "INT8"}, sha256 {hef_sha or HEF["sha"] + " 【전체 해시】"}).', False),
    ('실행과 재현', True),
    ('하네스는 bench/run.sh를 환경변수 없이 실행한다. run.sh의 기본값은 MODEL=D, PRELOAD=50, PY=~/venv_hl/bin/python, --rgb cv2 --inflight 4이다. '
     '실행 코드는 hailo/08_harness_run.py(11-20 이후 변경 없음). 파이썬 환경 ~/venv_hl은 시스템 패키지를 상속한 venv에 opencv-python-headless==5.1.0.95를 설치한 것이다. '
     f'run.sh sha256: {run_sha if run_sha else "【logs/" + LOGNAME + "/env.json의 hashes 값】"} '
     f'(하네스가 측정 시작 때 env.json에 기록한 값과 제출 파일이 같다).', False),
    ('소스: https://github.com/honey0127/mokerton-track2 (브랜치 final/hailo-convert) 【제출 시점 커밋·태그】', False),
    ('예선 대비 바뀐 것 (참고)', True),
    ('예선은 ONNX Runtime CPU INT8(QDQ, Detect 디코드 FP32 유지)로 모델 추론 구간만 쟀다. 본선은 같은 FP32 모델(D)을 Hailo DFC로 다시 양자화·컴파일해 NPU에 올리고, '
     '전처리·추론·후처리 전체를 파이프라인으로 묶어 시스템 단위로 잰다.', False),
]
insert_after(P[18]._p, sys_lines)
remove(P[18])

# ============================================================ 3. 하드웨어 이식
t = T[4]
set_cell(t.rows[0].cells[0], '☑　NPU 정상 동작 — 전 연산이 Hailo 에서 수행됨')
set_cell(t.rows[3].cells[1],
         '□ INT8　□ INT4　☑ 혼합 (구성: 가중치 4비트 2개 층 conv12·conv22, 전체 가중치의 24% / 나머지 가중치와 모든 활성값 8비트)' if W4 else
         '☑ INT8　□ INT4　□ 혼합 (가중치·활성값 모두 8비트. INT4 혼합은 보드 검증까지 시험했으나 최종 구성에서 제외 — 아래 「INT4 혼합 시험」)')
set_cell(t.rows[4].cells[1], 'DFC 5.4.0 / HailoRT 5.1.1 / 펌웨어 5.1.1')
int4_common = ('전 층 4비트(a8_w4)는 에뮬레이터 holdout 24.81로 무너졌다. DFC의 auto_4bit_weights_ratio로 4비트 가중치 비율을 0.10 / 0.20 / 0.40으로 바꿔 시험했다 '
               '(holdout: INT8 90.44, r10 90.53, r20 90.12, 0.40 89.18). 층은 DFC가 비율에 맞춰 자동으로 골랐고, r20에서 conv12·conv22 두 층(전체 가중치의 24%)이 4비트가 됐다. '
               '보드 NPU 단독 처리량은 INT8 499.89, r10 494.58, r20 499.75 /s로 차이가 없었고, HEF 파일은 r20이 INT8보다 15% 컸다(4,767,744 B 대 4,141,056 B).')
int4_tail = (' 【층 선택 근거와 r10이 아닌 r20을 고른 이유 — holdout은 r10이 높다. eval_val로 고른 것이 아님을 밝힐 것】 '
             '양자화 설정(.alls)은 bench/model_scripts/에 넣었다.' if W4 else
             ' 처리율·크기·정확도 어느 쪽에서도 INT8보다 나은 점이 측정되지 않았고, 선언서 2절(가중치·활성값 모두 8비트)과도 맞추기 위해 최종 구성은 INT8로 했다. '
             '같은 파이프라인에 r20 HEF를 넣은 콜드 30분 측정(12-01)도 참고 기록으로 logs/D_cold_final/에 첨부한다: '
             '484.78 /s, p50 8.074 / p99 10.115 ms, 139.1 MB, 콜드 스타트 1.555 s, eval_val 89.22 / Pedestrian 82.49. '
             '시험에 쓴 .alls는 bench/model_scripts/에 넣었다.')
port = [
    ('NPU 그래프와 연산 비율', True),
    ('모델의 합성곱과 정규화는 전부 NPU에서 정수 연산으로 돈다. CPU에서 도는 것은 letterbox·색 변환(전처리)과 DFL 디코드·NMS(후처리)뿐이며, 질의응답 2판 1절 기준으로 폴백이 아니다. '
     '보드의 hailortcli parse-hef는 HEF를 3개 context로 표시한다(INT8·INT4 혼합 모두). 【parse-hef 출력 요약】', False),
    ('변환 과정', True),
    ('① parse: Detect의 마지막 Conv 4개(cv2.0.2, cv3.0.2, cv2.1.2, cv3.1.2)를 end node로 지정해, 디코드·NMS를 그래프 밖(CPU)으로 뺐다. '
     '② optimize: 학습 split에서만 뽑은 보정 이미지 256장(eval_val과 겹침 검사 통과), optimization_level 0. '
     '③ compile: compiler_optimization_level=max. ④ 에뮬레이터 채점: 양자화 전(FP) 단계 holdout 점수가 ONNX FP32와 같아(91.67) 전처리·디코드 경로를 검증했고, INT8 손실은 holdout −1.23점이었다. '
     f'⑤ 보드: NPU 단독 처리량(hailortcli run2) {HEF["npu"]} /s.', False),
    ('막힌 곳과 대응', True),
    ('· 모델이 칩 한 번에 들어가지 않아 여러 context로 나뉜다. 원인은 LCU 자원(P5 있는 구조 142, 없는 구조 118, 한도 80)으로 해상도가 아니라 구조가 정한다. 공식 YOLO11n도 142였다. '
     'context를 줄이는 대신 NPU를 쉬지 않게 하는 쪽(비동기 파이프라인)으로 풀었다.', False),
    ('· 공용 PC의 GPU(RTX 5070)가 DFC에 포함된 TensorFlow와 맞지 않아 양자화를 CPU로만 돌렸다. 그래서 GPU가 필요한 optimization_level 2 이상(finetune)은 쓰지 못했다.', False),
    ('· 툴체인 조합: DFC 5.4.0으로 만든 HEF를 HailoRT 5.1.1 / 펌웨어 5.1.1에서 실행한다. 안내문 5절의 오류(HAILO_NOT_IMPLEMENTED(7), HEF_FILE_CORRUPTED(91)) 없이 로드되고 30분 측정을 여러 번 마쳤으며, '
     '보드 정확도가 에뮬레이터와 일치했다. 질의응답 2판 5절("Pi에서 한 번이라도 돌아간 적이 있는 팀은 그대로")에 따라 조합을 유지했고 선언서 5·6절에 기재했다.', False),
    ('INT4 혼합 시험' + ('' if W4 else ' (최종 구성에서 제외)'), True),
    (int4_common + int4_tail, False),
]
insert_after(P[23]._p, port)
remove(P[22]); remove(P[23])

# ============================================================ 4. 최적화 내역
opt_pre = [
    ('선언 이전(11-19 → 11-28, 참고)', True),
    ('11-19 보드 첫 측정에서 한 장씩 직렬로 처리하면 NPU 단독 처리량에 크게 못 미쳤다(D: 전체 약 41장/s, 이미지 파일 읽기 포함). '
     '비동기 제출로 전처리·NPU·후처리를 겹치고 perfmax HEF를 써서 선언 현재값(472.4 /s, 동시 처리 5장)에 이르렀다. 아래 표는 선언 이후의 변경만 분해한다.', False),
    ('표의 값은 모두 하네스 0.9.2로 잰 것이다. 마지막 줄은 30분 콜드, 나머지는 2분 시험이며 2분 시험의 처리율에는 시작 구간이 섞여 있다. '
     '콜드 스타트는 콜드 측정끼리만 비교한다.', False),
]
insert_after(P[26]._p, opt_pre)
remove(P[26])
final_line = (f'— (최종 공식 30분: {g("throughput_per_s", 2)} /s, {g("p50_ms", 3)} / {g("p99_ms", 3)} ms, '
              f'{g("peak_rss_mb", 1)} MB, {g("cold_start_s", 3)} s)')
t = T[5]
rows = [
    ('OpenCV 4.10.0(Debian 패키지, GUI 포함) → 5.1.0 헤드리스(pip 휠)',
     '선언서 달성 수단. import 시간·메모리 대부분이 OpenCV 라이브러리 로드였다(단독 측정: 재부팅 직후 import 2.36 → 0.59 s, 메모리 증가 106.8 → 15.6 MB)',
     '동시 처리 5장 유지, 2분: 처리율 472.4 → 490.4 /s, p50 10.20 → 9.94 ms, p99 12.60 → 11.43 ms, 메모리 242.2 → 137.8 MB. 품질 88.36 → 88.59(리사이즈 반올림 차이, 잡음 범위)'),
    ('동시 처리 상한(--inflight) 5 → 4',
     '선언서 달성 수단. 지연 ≈ 동시 처리 장수 ÷ 처리율이므로 깊이를 줄여 p50·p99 목표 운영점으로 옮긴다',
     '2분: p50 9.94 → 8.15 ms, p99 11.43 → 10.10 ms, 처리율 490.4 → 476.7 /s(−2.8%), 메모리 변화 없음. 콜드 2분: 473.4 /s, 8.17 / 10.05 ms, 콜드 스타트 1.555 s'),
    ('HEF INT8 → INT4 혼합(w4_r20)' if W4 else '(시험 후 제외) HEF INT8 → INT4 혼합(w4_r20)',
     'INT4 활용(이식 항목). 품질·처리율 손실 없이 가중치 일부를 4비트로 줄일 수 있는지 실증' if W4 else
     'INT4 활용 시험. 이득이 측정되지 않았고 선언서 2절(8비트)과 맞추기 위해 최종에서 제외(3절)',
     '2분: 480.6 /s, 8.09 / 10.17 ms, 138.5 MB — 앞 줄과 2분 표본 오차 범위 안. NPU 단독 499.89 → 499.75 /s. 품질 88.59 → 89.22(잡음 범위, "향상"으로 보지 않음). HEF 크기는 오히려 15% 큼(원인 미확인)'
     + ('' if W4 else '. 콜드 30분 참고 기록: 484.78 /s, 8.074 / 10.115 ms')),
    ('쓰지 않은 달성 수단: 전처리 스레드 2개, 후처리·단계 사이 대기 축소, 프레임 디코드 병렬화',
     '선언서 4절에 적었으나 위 두 변경만으로 목표를 넘었다', final_line),
]
for ri, (a, b, c) in enumerate(rows, start=1):
    set_cell(t.rows[ri].cells[0], a); set_cell(t.rows[ri].cells[1], b); set_cell(t.rows[ri].cells[2], c)

# ============================================================ 5. 측정 결과
tp, p50, p99 = num("throughput_per_s"), num("p50_ms"), num("p99_ms")
seg50 = (LOG or {}).get("segments_p50") or {}
seg99 = (LOG or {}).get("segments_p99") or {}
aif = num("avg_in_flight")


def sg(dct, k):
    v = dct.get(k)
    return f"{v:.3f}" if isinstance(v, (int, float)) else "【 】"


npu_ratio = f"{tp / HEF['npu'] * 100:.1f}%" if tp else "【 】%"
little = f"{4 / tp * 1000:.2f} ms" if tp else "【 】 ms"
res = [
    ('병목은 NPU다', True),
    (f'30분 평균 처리율 {g("throughput_per_s", 2)} /s는 같은 HEF의 NPU 단독 처리량(hailortcli run2, {HEF["npu"]} /s)의 {npu_ratio}다. '
     'CPU 구간(전처리·후처리)은 NPU와 겹쳐 돌기 때문에 처리율을 거의 깎지 않는다. 더 올릴 수 있는 처리율은 몇 % 남짓이다.', False),
    ('지연은 파이프라인 깊이가 정한다', True),
    (f'리틀의 법칙으로 평균 지연 ≈ 동시 처리 장수 ÷ 처리율 = 4 ÷ {g("throughput_per_s", 2)} = {little}이고, 실측 p50은 {g("p50_ms", 3)} ms다. '
     f'하네스가 잰 평균 동시 처리 장수(avg_in_flight)는 {f"{aif:.2f}" if aif is not None else "【 】"}로, 파이프라인이 거의 항상 차 있다. '
     f'구간별 p50은 전처리 {sg(seg50, "pre")} ms, 추론 {sg(seg50, "infer")} ms, 후처리 {sg(seg50, "post")} ms다(result.json latency_ms). '
     'total의 대부분은 NPU 순서를 기다리는 시간이다.', False),
    ('p99가 p50보다 높은 이유', True),
    (f'p99/p50 = {f"{p99 / p50:.2f}" if p50 and p99 else "【 】"}다. 구간별 p99는 전처리 {sg(seg99, "pre")}, 추론 {sg(seg99, "infer")}, 후처리 {sg(seg99, "post")} ms다. '
     '【가장 크게 늘어나는 구간을 보고 원인을 적는다. 후보: 파이썬 스레드 사이의 스케줄링(GIL), 후처리 검출 수에 따른 NMS 시간 차이】', False),
]
insert_after(P[29]._p, res)
remove(P[29])

# ============================================================ 6. 지속 운전
L = LOG or {}
r2, rl = L.get("rss_2nd_min_median_mb"), L.get("rss_last_min_median_mb")
soak = [
    (f'지연 변화율(첫 1분 제외, 마지막 1분 p50 ÷ 둘째 1분 p50)은 {g("drift_excl_first_min", 4)}이다. '
     f'30분 동안 온도는 시작 {g("temp_start_c", 1, " ℃")}에서 최고 {g("temp_max_c", 1, " ℃")}였고, 종료 시 throttled={thr if thr else "【 】"}로 스로틀링이 한 번도 없었다. '
     f'최저 CPU 클럭 {g("cpu_khz_min")} kHz. 피크 메모리 {g("peak_rss_mb", 1)} MB(그룹 VmHWM 합)이고, RSS 중앙값은 둘째 1분 {r2 if r2 else "【 】"} MB → 마지막 1분 {rl if rl else "【 】"} MB로 시간에 따라 늘지 않았다. '
     f'참고로 첫 1분을 포함한 변화율(마지막 1분 ÷ 처음 1분)은 {g("drift_last_over_first", 4)}다.', False),
]
figdir = Path(A.fig_dir) if A.fig_dir else None
for fn, cap in (("fig6_1_per_minute.png", "그림 6-1. 1분 단위 지연 p50·p99와 그 분의 최고 온도 (result.json per_minute)"),
                ("fig6_2_samples.png", "그림 6-2. 1초 단위 온도·CPU 클럭·메모리(RSS, VmHWM) (samples.csv)")):
    if figdir and (figdir / fn).exists():
        soak += [("__img__", str(figdir / fn)), (cap, False)]
    else:
        soak.append((f'【{cap}】', False))
soak.append(('【해석: 첫 1분이 느린 정도(파일 캐시가 빈 콜드 시작), 온도가 평형에 닿는 시점】', False))
insert_after(P[32]._p, soak)
remove(P[32])

# ============================================================ 7. 정확도 검증
t = T[6]
set_cell(t.rows[0].cells[1], 'KITTI 2D Object Moderate 난이도 AP(40점 보간), Car·Pedestrian·Cyclist 평균 + Pedestrian 별도 하한. KITTI 공식 판정 방식을 옮긴 scripts/kitti_eval.py. 예측 임계값 0.001')
set_cell(t.rows[1].cells[1], 'eval_val 1000장(KITTI training 중 학습·보정·모델 선택에 쓰지 않은 분할). Moderate 정답 Car 2091 / Pedestrian 473 / Cyclist 138. 목록 splits/eval_val.txt 【sha256】')
set_cell(t.rows[2].cells[1], f'{FP32} (같은 모델의 ONNX FP32, 같은 평가셋)')
set_cell(t.rows[3].cells[1],
         f'{APv[0]:.2f} — Car {APv[1]:.2f} / Pedestrian {APv[2]:.2f} / Cyclist {APv[3]:.2f} (FP32 대비 −{FP32 - APv[0]:.2f}점)\n'
         f'임계값 0.25(처리율·지연 측정과 같은 조건): {c025_txt}\n'
         '이미지 단위 bootstrap 95% 구간(1,000회): 평균 【 】, Pedestrian 【 】 (scripts/kitti_bootstrap.py)')
others = "INT8 88.59, r10 88.37, r20 89.22"
acc = [
    ('예측은 30분 측정과 같은 HEF·전처리·디코드 코드로, 30분 구간 밖에서 eval_val 1000장을 한 장씩 한 번만 통과시켜 만들었다(PRELOAD=1000, --once, conf 0.001). '
     '순환 공급한 50장은 holdout 목록에서 뽑았고 정확도 검증에 쓰지 않았다.', False),
    ('재계산: python3 scripts/kitti_eval.py --gt eval/gt --pred eval/pred --split eval/splits/eval_val.txt  (제출물의 eval/ 폴더만으로 같은 값이 나오는 것을 제출 전에 확인했다)', False),
    (f'참고: 품질 변형 간 차이({others})는 잡음 범위로 본다. Pedestrian 정답이 473개뿐이라 리사이즈 라이브러리만 바꿔도 1.6점 움직였다(선언서 4절).', False),
]
insert_after(P[36]._p, acc)
remove(P[36])

# ============================================================ 8. 자기 평가
over = (f'처리율 {pct("throughput_per_s", GOAL["tp"], False)}, p50 {pct("p50_ms", GOAL["p50"], True)}, '
        f'p99 {pct("p99_ms", GOAL["p99"], True)}, 메모리 {pct("peak_rss_mb", GOAL["mem"], True)}, '
        f'콜드 스타트 {pct("cold_start_s", GOAL["cold"], True)}, 품질 평균 +{(APv[0] / GOAL["ap"] - 1) * 100:.1f}%, '
        f'Pedestrian +{(APv[2] / GOAL["ped"] - 1) * 100:.1f}%')
allmet = all(met(i) == '☑' for i in range(7))
change_txt = (
    '바뀐 것은 셋이다: OpenCV 4.10.0 → 5.1.0 헤드리스, 동시 처리 5 → 4, HEF 정밀도(INT8 → INT4 혼합). 앞의 둘은 선언서 4절 달성 수단에 있다. '
    '선언서 2절은 "가중치·활성값 모두 8비트(4비트 층 없음)"로 적었고 5절에는 INT4 혼합 HEF를 진행 중이라고 적었다. 선언 이후 보드 검증을 마치고 가중치 24%를 4비트로 바꿨으며, '
    '층 위치·선택 근거·정확도 차이를 3·4절에 밝혔다. 【운영진 답변이 있으면 인용】'
    if W4 else
    '바뀐 것은 둘이다: OpenCV 4.10.0 → 5.1.0 헤드리스, 동시 처리 5 → 4. 둘 다 선언서 4절 달성 수단에 있다. HEF는 선언서 2절대로 INT8이다. '
    '선언서 5절에 진행 중이라고 적은 INT4 혼합은 보드에서 30분 측정까지 했으나 이득이 측정되지 않아 최종 구성에서 뺐다(3절).')
ev = [
    (('결과: 선언한 수치 목표 6개와 품질 하한 2개(평균·Pedestrian), 스로틀링 0회 조건을 모두 충족했다. 미달 항목은 없다.' if allmet else
      '결과: 【1절 표의 달성 여부를 보고 적는다】'), False),
    ('설계대로였던 것', True),
    ('· 메모리·콜드 스타트: 선언 전에 OpenCV 교체의 효과를 단독으로 재 두었고(import 2.36 → 0.59 s, 메모리 증가 106.8 → 15.6 MB), 예상대로 나왔다.', False),
    (f'· 지연: 동시 처리 4장 운영점에서 p50 9.0 ms 이하를 노렸고 {g("p50_ms", 3)} ms가 나왔다. 리틀의 법칙으로 계산한 값({little})과 맞는다.', False),
    (f'· 지속 운전: 선언 전 30분 측정 5회에서 마지막 1분 ÷ 처음 1분이 0.999~1.011이었고, 바뀐 구성의 공식 30분에서도 첫 1분 제외 변화율 {g("drift_excl_first_min", 4)}, '
     f'스로틀링 {"0회" if thr == "0x0" else "【 】"}로 유지됐다.', False),
    ('예상보다 좋았던 것 — 목표가 보수적이었다', True),
    ('선언서 4절은 "CPU 구간을 약 22% 줄여야 동시 처리 4장에서 450 /s에 닿는다"고 적었다. OpenCV 교체가 전처리를 그 이상 줄여 4장에서도 목표를 넘었다. '
     f'통합 구성을 재기 전에 선언해야 했으므로 개별 측정을 더한 예상에 여유를 뒀고, 그 결과 목표를 넘은 폭은 다음과 같다({over}). '
     '"선언 3일 만에 다 넘었으니 쉬운 목표였다"는 지적은 맞는 면이 있다. 다만 처리율과 지연을 한 구성에서 함께 맞추는 점은 선언 시점에 어떤 설정으로도 닿지 않았다(4절 표의 앞 두 줄).', False),
    ('쓰지 않은 달성 수단', True),
    ('전처리 스레드 2개, 후처리·대기 축소, 프레임 디코드 병렬화는 선언서에 적었으나 필요하지 않았다.', False),
    ('선언 이후 바뀐 것과 선언서의 관계', True),
    (change_txt + ' 측정 조건(입력 50장, 해상도, 임계값 0.25, 한 처리 단위의 정의, 재부팅 2분 뒤 시작)은 바꾸지 않았다.', False),
    ('정확도 표기', True),
    (f'선언 품질은 관례대로 임계값 0.001로 잰다(선언서 7절). 처리율·지연은 임계값 0.25로 재며, 이 조건의 AP는 '
     f'{f"{c025[0]:.2f}" if c025 else "【 】"}로 평균 하한 87.4보다 낮다. 하락은 Pedestrian·Cyclist에 몰려 있다. 두 값을 함께 밝힌다.', False),
]
insert_after(P[38]._p, ev)
remove(P[38])

for idx in (3, 4, 7, 10, 12, 13):
    remove(P[idx])
out = A.out or f'트랙2_본선_IBIZAGO_결과보고서_초안_{V.upper()}.docx'
d.save(out)
left = sum(1 for p in d.paragraphs for r in p.runs if r.text.startswith('【')) + \
       sum(1 for tb in d.tables for row in tb.rows for c in row.cells for p in c.paragraphs for r in p.runs if r.text.startswith('【'))
print('saved', out, '| 남은 노란 칸', left)
