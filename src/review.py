"""Build a local HTML comparison of original PDF crops and search records."""
from html import escape

def write_review(out, records, stats):
    html = ['''<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>ML Essentials | Extraction review</title>
<style>body{margin:0 auto;padding:3vw;max-width:1240px;background:#f6f8fa;color:#142b41;font:16px/1.55 system-ui}
h1{font-size:clamp(26px,4vw,42px);line-height:1.15;margin:.4em 0}h2{font-size:20px;margin:0 0 10px}
small,a{color:#00675e;font-weight:650}article{border-top:3px solid #08796c;border-radius:6px;background:white;margin:22px 0;padding:20px}
table{border-collapse:collapse;width:100%;font-size:14px}th,td{text-align:left;border:1px solid #ccd7df;padding:8px}th{background:#edf5f5}
img{display:block;width:100%;max-width:850px;margin:10px auto}div{overflow:auto}p{white-space:pre-line;max-width:90ch}
nav{position:sticky;top:0;background:#f6f8fa;padding:12px 0;display:flex;gap:16px;flex-wrap:wrap}article{scroll-margin-top:90px}
</style><small>NIDUSLAB &nbsp; / &nbsp; EXTRACTION REVIEW</small><h1>Machine Learning Essentials</h1>''']
    html.append(' · '.join(str(v)+' '+k.replace('_',' ') for k,v in stats.items()))
    html.append('<p>Compare each source crop with the extracted content. Page numbers refer to the PDF viewer. Use Ctrl+F to search. The full page text and prose records are in the adjacent JSON files.</p>')
    html.append('<nav><a href="#table">Tables</a><a href="#figure">Figures</a><a href="#equation">Equations</a><a href="#example">Worked examples</a></nav>')
    for kind in ('table','figure','equation','example'):
        first=True
        for r in records:
            group='example' if 'kind' in r else 'equation' if 'equation' in r else r['type']
            if kind!=group:
                continue
            label=r['label'] or ('Equation '+r['equation'] if 'equation' in r else 'Worked example')
            html.append(f'<article id="{kind if first else r["id"]}"><small>PDF PAGE {r["page"]} &nbsp; / &nbsp; {escape(r["section"])}</small><h2>{escape(label)}</h2>')
            first=False
            if 'asset' in r:
                html.append(f'<img alt="{escape(r["caption"])}" src="{r["asset"]}">')
            if 'rows' in r:
                html.append('<div><table><tr>'+''.join('<th>'+escape(v)+'</th>' for v in r['columns'])+'</tr>')
                for row in r['rows']:
                    html.append('<tr>'+''.join('<td>'+escape(v)+'</td>' for v in row)+'</tr>')
                html.append('</table></div>')
            else:
                html.append('<p>'+escape(r['text'])+'</p>')
            html.append('</article>')
    (out/'review.html').write_text('\n'.join(html)+'</html>',encoding='utf-8')
