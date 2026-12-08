"""Extract the specified book locally, preserving graph edges and table cells."""
import argparse
import hashlib
import json
import math
import re
from bisect import bisect_right
from pathlib import Path

import pymupdf as pdf

from .layout import EQUATIONS, FIGURES, SHA256, TABLES

ROOT = Path(__file__).resolve().parents[1]
BOOK = ROOT / 'data' / 'Machine_Learning_Essentials.pdf'
CAPTION = re.compile(r'^(Table|Figure) ([A0-9]+\.\d+\.\d+)\.\s+')
HEADING = re.compile(r'^([A1-9]\.\d+)\s+([A-Za-z].*)$')


def clean(text):
    """Keep real compound words and rejoin line breaks in prose and table cells."""
    for stem in ('high', 'long', 'two', 'seventy', 'gradient'):
        text = text.replace(stem + '-\n', stem + '-')
    text = text.replace('eigen-\ndecomposition', 'eigen-decomposition')
    text = re.sub(r'(?<=\w)-\n(?=[a-z])', '', text)
    return ' '.join(text.replace('–\n','–').split())


def read_table(page, number):
    bottom, cuts, starts, header = TABLES[number]
    cells = [[[] for _ in header] for _ in starts]
    for block in page.get_text('dict')['blocks']:
        for line in block.get('lines', []):
            for span in line['spans']:
                x, y = span['origin']
                if not starts[0] - 2 <= y < bottom or not span['text'].strip():
                    continue
                if number == '5.3.1' and x < 145:  # rotated row heading
                    continue
                row = bisect_right(starts, y + 2) - 1
                col = bisect_right(cuts, x)
                cells[row][col].append((round(y), x, span['text'].strip()))

    def value(parts):
        text = ''
        last_y = None
        for y, _, word in sorted(parts):
            if text:
                text += '\n' if last_y != y else ' '
            text += word
            last_y = y
        return clean(text).replace('k -', 'k-').replace('− ', '−')

    rows = [[value(cell) for cell in row] for row in cells]
    if any(not field for row in rows for field in row):
        raise ValueError(f'Empty cell in Table {number}. Check the layout profile.')
    return header, rows


def tree_paths(page, top, bottom):
    """Match each vector segment to a parent, a yes/no label and a child."""
    blocks = [((a+c)/2, (b+d)/2, s.strip())
              for a,b,c,d,s,*_ in page.get_text('blocks') if top < b < bottom]
    labels = [node for node in blocks if node[2] in ('yes', 'no')]
    nodes = [node for node in blocks if node not in labels]

    def nearest(pt, options):
        return min(options, key=lambda n: math.dist(pt, n[:2]))

    edges = {}
    for shape in page.get_drawings():
        r = shape['rect']
        if not (top < r.y0 < r.y1 < bottom and 17 < r.height < 23):
            continue
        line = shape['items'][0]
        if line[0] != 'l':
            continue
        start, end = line[1:]
        branch = nearest((start+end)/2, labels)[2]
        edges[nearest(start,nodes), branch] = nearest(end,nodes)
    if len(edges) != 6:
        raise ValueError('Unexpected tree geometry on the loan figure.')
    paths = []

    def walk(node, steps):
        if not node[2].endswith('?'):
            paths.append({'steps': steps, 'outcome': node[2]})
            return
        for answer in ('yes', 'no'):
            walk(edges[node,answer], steps + [{'question': node[2], 'answer': answer}])

    walk(min(nodes, key=lambda n:n[1]), [])
    return paths


def save_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + '\n', encoding='utf-8', newline='\n')


def _bbox(x0, y0, x1, y1):
    """Return a rounded [x0, y0, x1, y1] bounding box in PDF points."""
    return [round(float(x0), 2), round(float(y0), 2), round(float(x1), 2), round(float(y1), 2)]


def extract(book=BOOK, out=ROOT/'output'):
    book, out = Path(book), Path(out)
    digest = hashlib.sha256(book.read_bytes()).hexdigest()
    if digest != SHA256:
        raise ValueError('This layout profile needs the original 48-page Machine_Learning_Essentials.pdf. Check the input file.')
    (out/'assets').mkdir(exist_ok=True, parents=True)
    records, pages, sections = [], [], {}
    with pdf.open(book) as doc:
        chapter_pages = {n: title for level,title,n in doc.get_toc() if level == 1}
        titles = {clean(title) for level,title,_ in doc.get_toc() if level == 2}
        for p in doc:
            for x,y,x1,y1,t,*_ in p.get_text('blocks'):
                match = HEADING.fullmatch(clean(t))
                if match and match[2] in titles and y > 40:
                    sections[match[1]] = clean(t)
        current = 'Front matter'
        for n,p in enumerate(doc,1):
            blocks = sorted(p.get_text('blocks'), key=lambda b:(b[1],b[0]))
            pages.append({'page':n, 'text':p.get_text(sort=True)})
            if n in chapter_pages:
                current = chapter_pages[n]
            if n < 5:
                continue
            zones = []
            page_records = []
            for x,y,x1,y1,text,*_ in blocks:
                m = CAPTION.match(text)
                if m:
                    kind, num = m[1].lower(), m[2]
                    caption = clean(text[m.end():])
                    section = sections[num.rsplit('.',1)[0]]
                    rec = dict(page=n, section=section, type=kind, label=m[1]+' '+num, caption=caption)
                    if kind == 'table':
                        top, bottom = y-2, TABLES[num][0]
                        header, rows = read_table(p,num)
                        rec.update(columns=header, rows=rows)
                        body = [' | '.join(f'{key} = {v}' for key,v in zip(header,row)) for row in rows]
                        rec['text'] = caption + '\n' + '\n'.join(body)
                    else:
                        top, note = FIGURES[num]
                        bottom = y1+1
                        rec['text'] = caption + ' ' + note
                        if num=='7.1.1':
                            rec['paths'] = tree_paths(p,top,y)
                            for path in rec['paths']:
                                parts = [s['question']+' '+s['answer'] for s in path['steps']]
                                rec['text'] += '\n'+' → '.join(parts+[path['outcome']])
                    zones.append((top,bottom))
                    rec['asset'] = f'assets/{kind}_{num}.png'
                    rec['bbox'] = _bbox(30, top, 475, bottom)
                    p.get_pixmap(matrix=pdf.Matrix(2,2),clip=pdf.Rect(30,top,475,bottom)).save(out/rec['asset'])
                    page_records.append(rec)
                elif text.startswith('Worked Example'):
                    r = next(g['rect'] for g in p.get_drawings()
                             if g['rect'].width>320 and g['rect'].y0 < y < g['rect'].y1)
                    zones.append((r.y0,r.y1))
            if n in EQUATIONS:
                a,b,number,title,equation = EQUATIONS[n]
                if '('+number+')' not in p.get_text():
                    raise ValueError('Equation mismatch on page '+str(n))
                zones.append((a,b))
                page_records.append(dict(page=n,section=sections[number.rsplit('.',1)[0]],
                                         type='formula',label='',equation=number,text=title+' — '+equation,
                                         bbox=_bbox(30, a, 475, b)))
            for x,y,x1,y1,t,*_ in blocks:
                clean_text = clean(t)
                if y < 40 or (y>667 and clean_text.isdigit()) or not clean_text:
                    continue
                if t.startswith('Worked Example'):
                    a,b = next((a,b) for a,b in zones if a<y<b)
                    body = clean(p.get_text(clip=pdf.Rect(25,a,480,b)))
                    item = dict(page=n,section=current,type='text',label='',kind='worked_example',
                                text=body,bbox=_bbox(25, a, 480, b))
                    if n==16:
                        match = re.search(r'intercept of ([\d.]+), a weight of ([\d.]+).*?weight of ([−\d.]+) on age',body)
                        if not match:
                            raise ValueError('Cannot parse house-price coefficients.')
                        values=[float(v.replace('−','-')) for v in match.groups()]
                        item.update(type='formula', model=dict(zip(['intercept','area_m2','age_years'],values)),
                                    unit='thousands of dollars')
                    page_records.append(item)
                    continue
                if any(a <= (y+y1)/2 <= b for a,b in zones):
                    continue
                if clean_text in sections.values():
                    current=clean_text
                    continue
                if clean_text in ('Exercises','Chapter Summary'):
                    current=clean_text+' — '+next(chapter_pages[k] for k in sorted(chapter_pages,reverse=True) if k<=n)
                    continue
                if clean_text.isdigit() and n in chapter_pages:
                    continue
                page_records.append(dict(page=n,section=current,type='text',label='',text=clean_text,
                                         bbox=_bbox(x, y, x1, y1)))
            page_records.sort(key=lambda r: (r['bbox'][1], r['bbox'][0]))
            for order, rec in enumerate(page_records, 1):
                rec['reading_order'] = order
                records.append(rec)

    for idx,rec in enumerate(records,1):
        rec['id']=f'p{rec["page"]:02}-{idx:04}'
    stats={'pages':len(pages), 'tables':sum(x['type']=='table' for x in records),
           'figures':sum(x['type']=='figure' for x in records),
           'numbered_equations':sum('equation' in x for x in records),
           'worked_examples':sum(x.get('kind')=='worked_example' for x in records)}
    if list(stats.values()) != [48,15,18,4,10]:
        raise ValueError(f'Incomplete extraction: {stats}')
    save_json(out/'pages.json', pages)
    save_json(out/'records.json', records)
    save_json(out/'manifest.json', {'sha256':digest,**stats})
    from .review import write_review
    write_review(out,records,stats)
    return records


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pdf',type=Path,default=BOOK)
    parser.add_argument('--out',type=Path,default=ROOT/'output')
    args=parser.parse_args()
    try:
        data=extract(args.pdf,args.out)
        print(f'Extracted {len(data)} records. Open {args.out / "review.html"}')
    except (OSError,ValueError,RuntimeError,KeyError,StopIteration) as exc:
        parser.exit(1,f'Extraction failed: {exc}\n')
