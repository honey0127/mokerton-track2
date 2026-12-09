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
    "int8": dict(file="D_640x192_perfmax.hef", sha="da393c4f795160a58f29e3fb15b1f00715252dda2259f64bd88ea361f3cdefe8", npu=499.89, runmd5="8f6b9b48…",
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
insert_after(P[2]._p, [("【초안 · 최종 HEF = INT8판 · 12-09 콜드 30분 로그 기준. 노란 칸은 팀이 채운다. 제출 전에 이 문단을 지운다.】", False)])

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

for _ri in range(1, 7):
    set_cell(T[1].rows[_ri].cells[0], '☑')

# ============================================================ 1. 요약
thr = (LOG or {}).get("throttled_end")
if isinstance(thr, str) and thr.startswith("throttled="):
    thr = thr.split("=", 1)[1]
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
     f'({"INT4 혼합" if W4 else "INT8"}, sha256 {hef_sha or HEF["sha"]}).', False),
    ('실행과 재현', True),
    ('하네스는 bench/run.sh를 환경변수 없이 실행한다. run.sh의 기본값은 MODEL=D, PRELOAD=50, PY=~/venv_hl/bin/python, --rgb cv2 --inflight 4이다. '
     '실행 코드는 hailo/08_harness_run.py(11-20 이후 변경 없음). 파이썬 환경 ~/venv_hl은 시스템 패키지를 상속한 venv에 opencv-python-headless==5.1.0.95를 설치한 것이다. '
     f'run.sh sha256: {run_sha if run_sha else "【logs/" + LOGNAME + "/env.json의 hashes 값】"} '
     f'(하네스가 측정 시작 때 env.json에 기록한 값과 제출 파일이 같다).', False),
    ('소스: https://github.com/honey0127/mokerton-track2 (브랜치 final/hailo-convert, 커밋 1938ba9). 저장소의 08_harness_run.py·HEF는 bench/와 바이트 단위로 같고, 최종 run.sh는 bench/run.sh가 기준이다. 【제출 시점 태그】', False),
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
               '보드 NPU 단독 처리량은 INT8 499.89, r10 494.58, r20 499.75 /s로 차이가 없었고, HEF 파일은 r20이 INT8보다 15% 컸다(4,767,744 B 대 4,141,056 B). '
               '층은 민감도를 재서 고른 것이 아니다. DFC 자동 배정은 가중치가 많은 층부터 고르며(conv22 294.9k → conv12 147.5k → …), 팀이 한 일은 비율을 바꿔 가며 품질 손실 0.5점 이내인 가장 높은 비율을 찾은 것이다.')
int4_tail = (' 【층 선택 근거와 r10이 아닌 r20을 고른 이유 — holdout은 r10이 높다. eval_val로 고른 것이 아님을 밝힐 것】 '
             '양자화 설정(.alls)은 bench/model_scripts/에 넣었다.' if W4 else
             ' 같은 파이프라인에 r20 HEF를 넣은 콜드 30분 측정(12-01)은 484.78 /s, p50 8.074 / p99 10.115 ms, 139.1 MB, 콜드 스타트 1.555 s, eval_val 89.22 / Pedestrian 82.49였다. '
             '최종(INT8) 대비 파이프라인 처리율이 약 1% 높고(30분·웜 10분·2분 시험 모두 같은 방향, 원인은 재지 않았다) p99와 메모리는 INT8이 조금 낫다. '
             '품질 차이 +0.62점은 같은 재표본으로 본 95% 구간이 [−0.12, +1.50]으로 0과 구분되지 않는다. '
             '1%는 선언 목표 달성 여부를 바꾸지 않으므로, 선언서 2절(가중치·활성값 모두 8비트)과 맞추기 위해 최종 구성은 INT8로 했다. '
             'HEF·모델 스크립트(w4_r20.alls)·30분 로그 원본·예측은 제출물의 reference_int4/에 참고 기록으로 넣었다.')
port = [
    ('NPU 그래프와 연산 비율', True),
    ('모델의 합성곱과 정규화는 전부 NPU에서 정수 연산으로 돈다. CPU에서 도는 것은 letterbox·색 변환(전처리)과 DFL 디코드·NMS(후처리)뿐이며, 질의응답 2판 1절 기준으로 폴백이 아니다. '
     '보드에서 hailortcli parse-hef로 최종 HEF를 읽은 결과(12-09): 호환 대상 HAILO15H·HAILO10H, 네트워크 그룹 D_640x192, Multi Context 3개. '
     '입력 input_layer1 UINT8 NHWC(192×640×3) 하나, 출력 UINT8 4개 — conv51 (24×80×64), conv54 (24×80×3), conv61 (12×40×64), conv64 (12×40×3). '
     '출력 4개가 stride 8·16의 박스(DFL 64채널)·클래스(3채널) 텐서이고, 그 뒤의 디코드·NMS만 CPU에서 돈다. INT4 혼합 HEF도 같은 3개 context로 표시된다.', False),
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
     'INT4 활용 시험. 품질 손실 없이 가중치 일부를 4비트로 줄일 수 있는지 실증. 선언서 2절(8비트)과 맞추기 위해 최종에서 제외(3절)',
     '콜드 30분끼리: 처리율 479.78 → 484.78 /s(+1.0%), p50 8.154 → 8.074 ms, p99 10.063 → 10.115 ms, 메모리 137.8 → 139.1 MB. NPU 단독 499.89 → 499.75 /s. 품질 88.59 → 89.22(95% 구간이 0을 포함, "향상"으로 보지 않음). HEF 크기는 오히려 15% 큼(원인 미확인)'
     + ('' if W4 else '')),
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
     'p50에서 p99로 가며 추론 구간이 1.75 ms, 후처리 0.43 ms, 전처리 0.40 ms 늘어난다. 늘어나는 몫의 대부분은 추론 구간이고, 이 구간에는 NPU 차례를 기다리는 시간이 들어 있다. '
     '4장이 겹쳐 도는 구조에서 제출·완료 순서가 어긋날 때 한 장이 한 차례 더 기다리는 것으로 본다(추정 — 구간을 더 쪼개 재지는 않았다). 30분 동안 분 단위 p99는 9.98~10.23 ms 안에 있었다.', False),
    ('반복 측정', True),
    ('최종 파이프라인(OpenCV 5.1 헤드리스, 동시 처리 4장, INT8)으로 두 날(12-01, 12-09)에 걸쳐 다섯 번 쟀다. 12-01 웜 2분 476.7 /s · 8.149 / 10.097 ms · 138.5 MB, 12-01 콜드 2분 473.4 /s · 8.166 / 10.049 ms · 137.6 MB · 콜드 스타트 1.555 s, '
     '12-01 웜 2분(run.sh 기본값만으로) 475.5 /s · 8.169 / 10.138 ms · 137.8 MB, 12-09 콜드 30분(공식) 479.78 /s · 8.154 / 10.063 ms · 137.8 MB · 1.555 s, 12-09 웜 10분 479.90 /s · 8.149 / 10.043 ms · 137.7 MB. '
     '다섯 번 모두 수치 목표 안이고, 재부팅 직후 두 번의 콜드 스타트는 8일 간격을 두고 1.555 s로 같았다. 2분 시험의 처리율이 낮은 것은 시작 구간이 전체 평균에 섞이기 때문이다. 웜 10분 로그는 logs/D_warm_final_int8/에 함께 넣었다.', False),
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
soak += [('60분 연속 측정 (참고)', True),
         ('요구된 30분을 넘어서도 유지되는지 보려고, 같은 run.sh·같은 HEF로 공식 측정 뒤 재부팅 없이 60분을 쟀다(12-09 21:21 시작, 하네스 0.9.2, label warm, 로그 extra/D_soak60_int8/). '
          '처리율 481.17 /s(1,732,240회), p50 8.143 / p99 9.992 ms, 피크 메모리 138.3 MB, 첫 1분 제외 변화율 1.0018, 최고 61.7 ℃, 최저 클럭 2,400,000 kHz, 시작·종료 throttled=0x0. '
          '분 단위 p50은 60분 내내 8.130~8.156 ms, p99는 9.895~10.122 ms 안에 있었고, 앞 30분(8.130 → 8.146)과 뒤 30분(8.141 → 8.148)이 구분되지 않는다. '
          '메모리는 1분 이후 136.9~138.2 MB에서 움직였고 늘어나는 추세가 없었다.', False),
         ('__img__', str(figdir / 'fig6_3_soak60.png')) if figdir and (figdir / 'fig6_3_soak60.png').exists() else ('【그림 6-3】', False),
         ('그림 6-3. 60분 연속 측정의 1분 단위 지연 p50·p99와 최고 온도 (extra/D_soak60_int8/result.json)', False)]
soak.append(('해석: 첫 1분 p50은 8.141 ms, 둘째 1분 8.142 ms, 마지막 1분 8.159 ms로 처음부터 끝까지 0.02 ms 안에서 움직였다. 콜드 시작의 비용은 지연이 아니라 콜드 스타트 시간(1.555 s, 웜은 0.905 s)에만 나타난다. '
             '보드를 켠 직후라 시작 온도가 32.5 ℃로 낮았고, 8분쯤 59 ℃에 닿은 뒤 끝까지 58.4~60.6 ℃에서 머물렀다. 온도가 27 ℃ 오르는 동안 지연은 변하지 않았다. '
             '최저 CPU 클럭 1,600,000 kHz는 samples.csv 1,800줄 가운데 첫 줄(t=0.001 s, 부하가 걸리기 전) 하나뿐이고 나머지는 모두 2,400,000 kHz다. 스로틀링이 아니다(시작·종료 모두 throttled=0x0). '
             '변화율이 1.00에 머문 것은 우리가 통제해서 얻은 결과라기보다 온도가 클럭 제한 구간(80 ℃)과 멀었기 때문이다. 바로 이어 잰 웜 10분에서도 첫 1분 제외 변화율은 1.0001이었다.', False))
insert_after(P[32]._p, soak)
remove(P[32])

# ============================================================ 7. 정확도 검증
t = T[6]
set_cell(t.rows[0].cells[1], 'KITTI 2D Object Moderate 난이도 AP(40점 보간), Car·Pedestrian·Cyclist 평균 + Pedestrian 별도 하한. KITTI 공식 판정 방식을 옮긴 scripts/kitti_eval.py. 예측 임계값 0.001')
set_cell(t.rows[1].cells[1], 'eval_val 1000장(KITTI training 중 학습·보정·모델 선택에 쓰지 않은 분할). Moderate 정답 Car 2091 / Pedestrian 473 / Cyclist 138. 목록 eval/splits/eval_val.txt (sha256 fe94b4412be220ac3e6bc19784e1749fb3b0c6abdb0ed1e59b3dca8d4a7b55aa)')
set_cell(t.rows[2].cells[1], f'{FP32} (같은 모델의 ONNX FP32, 같은 평가셋)')
set_cell(t.rows[3].cells[1],
         f'{APv[0]:.2f} — Car {APv[1]:.2f} / Pedestrian {APv[2]:.2f} / Cyclist {APv[3]:.2f} (FP32 대비 −{FP32 - APv[0]:.2f}점)\n'
         f'임계값 0.25(처리율·지연 측정과 같은 조건): {c025_txt}\n'
         '이미지 단위 bootstrap 95% 구간(1,000회, seed 0): 평균 [86.55, 90.83], Pedestrian [78.92, 85.32] (eval/scripts/kitti_bootstrap.py, eval/bootstrap_int8.json)')
others = "INT8 88.59, r10 88.37, r20 89.22"
acc = [
    ('예측은 30분 측정과 같은 HEF·전처리·디코드 코드로, 30분 구간 밖에서 eval_val 1000장을 한 장씩 한 번만 통과시켜 만들었다(PRELOAD=1000, --once, conf 0.001). '
     '순환 공급한 50장은 holdout 목록에서 뽑았고 정확도 검증에 쓰지 않았다.', False),
    ('재현 확인: 12-09 공식 30분 측정을 마친 같은 Pi·같은 run.sh·같은 HEF로 eval_val 1000장 예측을 다시 만들었다. 예측 파일 1,000개(검출 21,822개)가 12-01에 만든 제출 예측과 바이트 단위로 모두 같았다(파일을 이름순으로 이은 sha256 be21e95366dc5698508d2cf4f61fe714feb7201905b3fbae69b38ff3f100fb63, eval/REPRO_1209.txt). '
     '따라서 제출한 예측은 30분 측정을 한 바로 그 구성의 출력이며, 8일 간격과 여러 번의 재부팅을 거쳐도 결과가 결정적으로 같다.', False),
    ('재계산: python3 scripts/kitti_eval.py --gt eval/gt --pred eval/pred --split eval/splits/eval_val.txt  (제출물의 eval/ 폴더만으로 같은 값이 나오는 것을 제출 전에 확인했다)', False),
    ('구간 읽기: Pedestrian은 구간 전체가 하한 77.0 위다. 평균은 점 추정 88.59로 하한 87.4를 1.19점 넘지만 구간 아래쪽(86.55)은 하한보다 낮다. 이 평가셋에서의 달성은 사실이고, 다른 1,000장을 뽑아도 하한 위라는 것을 95% 수준으로 보장하지는 못한다. '
     '구간 폭의 대부분은 정답이 138개뿐인 Cyclist에서 온다(표준편차 2.59). 임계값 0.25에서는 평균 86.14 [83.63, 88.73], Pedestrian 78.01 [73.27, 81.42]다.', False),
    ('검증 세트는 eval/SHA256SUMS(2,010줄)와 제출물 최상위 MANIFEST.sha256으로 고정했다. 제출 zip을 새 폴더에 풀어 해시 전부와 재채점 결과(88.59 / 97.00 / 81.91 / 86.87)가 Pi의 12-01 기록과 같음을 확인했다. 채점기는 numpy·numba만 쓰며 환경에 따른 차이는 없을 것으로 본다(소수 둘째 자리 반올림).', False),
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
    '선언서 5절에 진행 중이라고 적은 INT4 혼합은 보드에서 30분 측정까지 했고 파이프라인 처리율이 약 1% 높았으나, 선언서 2절과 맞추기 위해 최종 구성에서 빼고 참고 기록으로만 첨부했다(3절).')
ev = [
    (('결과: 선언한 수치 목표 6개와 품질 하한 2개(평균·Pedestrian), 스로틀링 0회 조건을 모두 충족했다. 미달 항목은 없다.' if allmet else
      '결과: 【1절 표의 달성 여부를 보고 적는다】'), False),
    ('설계대로였던 것', True),
    ('· 메모리: 선언서가 "단독 측정 근거가 있어 가장 확실하다"고 적은 항목이다. OpenCV 교체로 242.2 → 137.8 MB가 됐고, 단독 측정(메모리 증가 106.8 → 15.6 MB)과 맞는다.', False),
    (f'· 지연: 동시 처리 4장 운영점에서 p50 9.0 ms 이하를 노렸고 {g("p50_ms", 3)} ms가 나왔다. 리틀의 법칙으로 계산한 값({little})과 맞는다.', False),
    (f'· 지속 운전: 선언 전 30분 측정 5회에서 마지막 1분 ÷ 처음 1분이 0.999~1.011이었고, 바뀐 구성의 공식 30분에서도 첫 1분 제외 변화율 {g("drift_excl_first_min", 4)}, '
     f'스로틀링 {"0회" if thr == "0x0" else "【 】"}로 유지됐다.', False),
    ('환경 덕이었던 것', True),
    ('· 지연 변화율은 선언 때 이미 0.9999였던 유지 조건이다. 최고 60.6 ℃로 클럭 제한과 거리가 멀어 느려질 이유가 없었다. 방열 조건이 나쁜 곳에서도 같다고 주장하지 않는다.', False),
    ('처리율 목표(450)가 선언 현재값(472.4)보다 낮았던 이유', True),
    ('선언서 4절은 처리율을 "개선 목표가 아니라, 지연 목표를 달성하는 동안 깨지면 안 되는 하한"으로 걸었다. 카메라 15대 × 30 Hz = 450 /s가 요구이고, 현재값 472.4 /s(동시 처리 5장)는 그 요구를 이미 넘었지만 그때 지연은 p50 10.20 / p99 12.60 ms로 지연 요구(p99 11.1 ms — 30 Hz 프레임 주기 33.3 ms를 인지·추적융합·판단제어가 똑같이 나눈 인지 몫)를 넘었다. '
     '지연 요구에 맞는 동시 처리 4장에서는 434.9 /s로 처리율 요구에 못 미쳤다(11-20). 선언서가 "현재 시스템은 둘 중 하나만 된다"고 적은 지점이다. '
     '따라서 처리율 목표의 의미는 같은 운영점(동시 처리 4장)에서 434.9 → 450 /s 이상으로 올리는 것이었고, 결과는 479.78 /s(+10.3%)다. 지연은 p50 −12%, p99 −12%, 메모리 −34%, 콜드 스타트 −47%를 걸었다. '
     '선언서 4절 "남은 여지"에 적었듯 처리율은 선언 시점에 이미 NPU 단독 처리량(약 500 /s)의 94%였으므로, 현재값보다 높은 처리율을 목표로 걸어도 올릴 수 있는 폭은 최대 6% 남짓이었다. 결과(NPU 단독의 96%)로 보면 470 /s 안팎까지는 걸 수 있었고, 이 점은 목표 설정의 약점으로 인정한다.', False),
    ('해상도 선택의 대가', True),
    ('입력 640×192는 1280×384의 4분의 1 화소다(연산량도 7.66 → 1.90 GFLOPs로 4분의 1, 예선 보고서). 카메라 15대를 한 보드로 받는 처리율을 얻는 대신 작은 물체의 품질을 내줬다. '
     '보행자 손실의 원인은 양자화가 아니라 해상도다. 같은 구조(P5 제거)의 FP32끼리 비교하면 eval_val Pedestrian이 1280×384에서 90.4, 640×192에서 82.6으로 이미 7.8점 차이가 나고(예선 보고서 6.3절 단계별 분해 표), '
     '640×192 FP32 82.6에서 보드 INT8 최종 81.91까지는 0.7점이다. 1280×384 모델(예선 B)은 FP32 평균 94.82이고, 보드에서는 30분 처리율 약 194 /s로 카메라 6대 분량이었다(11-20 측정). '
     '선언한 시나리오가 "한 보드로 15대"이므로 640×192를 택했고, 보행자 검출이 안전과 바로 이어지므로 선언서는 평균과 별도로 Pedestrian 77.0 이상을 걸었고(현재값 80.33에서 리사이즈 차이로 생긴 변동 1.6점의 두 배를 뺀 선), 최종 81.91로 지켰다. 보행자 품질이 우선인 배치라면 1280×384로 카메라 수를 줄이는 쪽이 맞다.', False),
    ('예상보다 좋았던 것 — 목표가 보수적이었다', True),
    ('· 콜드 스타트: 선언서는 "OpenCV 교체만 넣으면 약 2.0초로 예상되어(3.76 − 1.77) 여유가 없고, 프레임 준비 단축이 함께 되어야 한다"고 적었다. 실제로는 프레임 디코드 병렬화 없이 OpenCV 교체만으로 1.555초가 나왔다. 예상보다 0.44초 빨랐고, 그 차이를 구간별로 나눠 재지는 않았다(OpenCV 5.1의 PNG 디코드가 빨라진 것으로 추정). 재부팅 직후 두 번(12-01, 12-09)의 값이 같았다.', False),
    ('선언서 4절은 "CPU 구간을 약 22% 줄여야 동시 처리 4장에서 450 /s에 닿는다"고 적었다. OpenCV 교체가 전처리를 그 이상 줄여 4장에서도 목표를 넘었다. '
     f'통합 구성을 재기 전에 선언해야 했으므로 개별 측정을 더한 예상에 여유를 뒀고, 그 결과 목표를 넘은 폭은 다음과 같다({over}). '
     '"선언 며칠 만에 다 넘었으니 쉬운 목표였다"는 지적은 맞는 면이 있다. 다만 처리율과 지연을 한 구성에서 함께 맞추는 점은 선언 시점에 어떤 설정으로도 닿지 않았다(4절 표의 앞 두 줄).', False),
    ('쓰지 않은 달성 수단', True),
    ('선언서 4절에 적은 수단 가운데 전처리 스레드 2개 + OpenCV 내부 스레드 1개, 후처리와 단계 사이 대기 축소, NPU 배치 제출, 프레임 50장 디코드 병렬화는 쓰지 않았다. OpenCV 교체와 동시 처리 5 → 4장만으로 목표를 넘었다.', False),
    ('선언 이후 바뀐 것과 선언서의 관계', True),
    (change_txt + ' 측정 조건(입력 50장, 해상도, 임계값 0.25, 한 처리 단위의 정의, 재부팅 2분 뒤 시작)은 바꾸지 않았다.', False),
    ('정확도 표기', True),
    (f'선언 품질은 관례대로 임계값 0.001로 잰다(선언서 7절). 처리율·지연은 임계값 0.25로 재며, 이 조건의 AP는 '
     f'{f"{c025[0]:.2f}" if c025 else "【 】"}로 평균 하한 87.4보다 낮다. 하락은 Pedestrian·Cyclist에 몰려 있다. 두 값을 함께 밝힌다.', False),
    ('측정 조건 대조 (근거는 모두 logs/D_cold_final_int8)', True),
    ('· 입력: 선언 50장 순환 → child_stderr.log "preload=50장 (67MB)"   · 해상도: 640×192 → 같음   · 검출 임계값: 0.25 → run.sh가 --conf를 넘기지 않아 08 기본값 0.25   '
     '· 한 처리 단위: 이미지 1장 → ITER 1줄, 863,607회   · 시작 조건: 재부팅 2분 뒤 → env.json uptime_s 121.3   · 단독 실행, 데스크톱 세션 없음 → proc_count_max 1, desktop_session false   '
     '· PCIe Gen 3 → 8.0GT/s   · 툴체인 DFC 5.4.0 / HailoRT 5.1.1 / 펌웨어 5.1.1 → env.json의 HailoRT-CLI 5.1.1, 펌웨어 5.1.1   · 스로틀링 0회 → 시작·종료 throttled=0x0   · run.sh → sha256이 env.json 기록과 같음', False),
    ('한계', True),
    ('· 툴체인이 Hailo가 검증한 조합이 아니다(DFC 5.4.0 + HailoRT 5.1.1). 선언서 5·6절에 미리 밝혔다.   · 전체 처리율이 NPU 단독의 96%라 지금 구조에서 더 올릴 여지는 몇 %다. 남은 CPU 구간은 DFL 디코드와 NMS다.   '
     '· 단독 실행 조건에서만 쟀다. CPU를 다른 프로그램과 나눠 쓰는 경우, 어두움·안개 같은 사진 조건은 재지 않았다. 연속 운전은 60분까지만 쟀다.   · 평균 품질의 95% 구간 아래쪽이 하한보다 낮다(7절).   '
     '· INT4 혼합의 층 선택은 도구의 자동 배정이며 층별 민감도는 재지 않았다.', False),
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
