#!/usr/bin/env python3
"""fill_report.py 가 만든 결과보고서 docx → 읽기 쉬운 md (표는 파이프 표, 셀 안 줄바꿈은 <br>)."""
import re, sys
import docx
from docx.table import Table
from docx.text.paragraph import Paragraph

src, out = sys.argv[1], sys.argv[2]
d = docx.Document(src)
W = '{http://schemas.openxmlformats.org/wordprocessingml/2006/main}'
lines = []
fig_n = 0


def ptext(p):
    return ''.join(r.text for r in p.runs).strip()


def is_bold_only(p):
    rs = [r for r in p.runs if r.text.strip()]
    return bool(rs) and all(r.bold for r in rs)


for el in d.element.body.iterchildren():
    if el.tag == W + 'p':
        p = Paragraph(el, d._body)
        if el.findall('.//' + W + 'drawing'):
            fig_n += 1
            lines += [f'![그림 6-{fig_n}](fig6_{fig_n}_{"per_minute" if fig_n == 1 else "samples"}.png)', '']
            continue
        t = ptext(p)
        if not t:
            continue
        if re.match(r'^\d\. ', t) or t in ('팀 정보', '제출물 목록') or t.startswith('최종 결과보고서'):
            lines += [('# ' if t.startswith('최종 결과보고서') else '## ') + t, '']
        elif is_bold_only(p):
            lines += [f'### {t}', '']
        else:
            lines += [t, '']
    elif el.tag == W + 'tbl':
        tb = Table(el, d._body)
        rows = []
        for row in tb.rows:
            cells, seen = [], set()
            for c in row.cells:
                if id(c._tc) in seen:      # 가로 병합 셀 중복 제거
                    continue
                seen.add(id(c._tc))
                cells.append('<br>'.join(x for x in (ptext(q) for q in c.paragraphs) if x).replace('|', '\\|'))
            rows.append(cells)
        n = max(len(r) for r in rows)
        rows = [r + [''] * (n - len(r)) for r in rows]
        lines.append('| ' + ' | '.join(rows[0]) + ' |')
        lines.append('|' + '---|' * n)
        for r in rows[1:]:
            lines.append('| ' + ' | '.join(r) + ' |')
        lines.append('')
open(out, 'w', encoding='utf-8').write('\n'.join(lines))
print('saved', out)
