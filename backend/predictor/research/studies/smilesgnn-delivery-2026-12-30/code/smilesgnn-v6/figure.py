"""Rebuild the validation interval plot from tables/paired.csv (standard library)."""
from html import escape
from pathlib import Path
import csv

ROOT = Path(__file__).resolve().parent
ROWS = [('Z1','Z1 chuỗi + đồ thị'), ('G2_q','GIN tinh chỉnh'), ('G','Đồ thị G'),
        ('PairG','Pair bỏ chuỗi'), ('Late','Ghép muộn'), ('Atom','Ghép từng nguyên tử'),
        ('Shuffle','Ghép xáo trộn'), ('RF','RF bank'), ('S_b1','Stack S_b1')]
svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1100 572" width="1100" height="572" role="img" aria-labelledby="title desc">',
       '<title id="title">So sánh AUROC validation của Pair với từng đối chứng</title>',
       '<desc id="desc">Pair cao hơn Z1. Khoảng chênh lệch với PairG và S_b1 đều chứa 0 trên cả hERG và Tox21.</desc>',
       '<rect width="1100" height="572" fill="#fafaf8" rx="14"/>',
       '<g font-family="DejaVu Sans,Arial,sans-serif">']


def t(x, y, s, size=15, color='#152f3e', weight=400, anchor='start'):
    svg.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}" fill="{color}">{escape(s)}</text>')


def line(x, y, x2, y2, color, stroke=1):
    svg.append(f'<line x1="{x}" y1="{y}" x2="{x2}" y2="{y2}" stroke="{color}" stroke-width="{stroke}"/>')


def fmt(x, places):
    return f'{x:+.{places}f}'.replace('.', ',').replace('-', '−') if x else '0'


with (ROOT/'tables/paired.csv').open() as file:
    data = {(r['dataset'], r['b']): r for r in csv.DictReader(file)
            if r['unit']=='generic_scaffold' and r['a']=='Pair'}
t(28, 40, 'Pair cải thiện bao nhiêu so với từng đối chứng?', 24, weight=700)
t(28, 70, 'Chênh lệch AUROC validation. Điểm bên phải mốc 0 nghiêng về Pair.', 16)
t(28, 114, 'Đối chứng', 16, weight=700)
for i, (_, label) in enumerate(ROWS):
    y = 151+i*39
    if i % 2 == 0:
        svg.append(f'<rect x="16" y="{y-17}" width="1068" height="35" fill="#eef2f2" rx="4"/>')
    t(28, y+5, label)
for j, (ds, label) in enumerate([('herg','hERG'), ('tox21','Tox21 · macro 12 nhiệm vụ')]):
    left = 245 + 424*j
    t(left, 114, label, 16, weight=700)
    x = lambda d: round(left+100+d*2450, 1)
    for k in (-.04, 0, .04, .08):
        line(x(k), 130, x(k), 482, '#74828a' if k == 0 else '#d4dfe2', 1.5 if k == 0 else 1)
        t(x(k), 505, fmt(k, 2), 13, color='#435b67', anchor='middle')
    for i, (key, _) in enumerate(ROWS):
        row = data[ds, key]
        lo, hi, diff = (float(row[u]) for u in ('lo','hi','diff'))
        y = 151+i*39
        color = '#0c7268' if lo>0 else '#aa4b1d' if hi<0 else '#42607b'
        svg.append(f'<g><title>{fmt(diff,4)} [{fmt(lo,4)} … {fmt(hi,4)}]</title>')
        line(x(lo), y, x(hi), y, color, 2.5)
        for k in (lo, hi):
            line(x(k), y-5, x(k), y+5, color, 2)
        svg.append(f'<circle cx="{x(diff)}" cy="{y}" r="5" fill="{color}"/>')
        t(left+397, y+5, fmt(diff,3), 15, color=color, weight=700, anchor='end')
        svg.append('</g>')
t(28, 545, 'Khoảng 95% từ 2.000 lần bootstrap theo scaffold tổng quát. Các mạng lấy trung bình xác suất 3 seed.', 14, '#435b67')
svg.append('</g></svg>')
(ROOT / 'tables/paired.svg').write_text('\n'.join(svg))
