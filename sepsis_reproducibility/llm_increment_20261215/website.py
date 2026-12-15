"""Build two separate self-contained research demonstrations. No patient files are read.
public: python website.py scenarios.json NEW_PUBLIC_HTML
local: python website.py scenarios.json NEW_PRIVATE_HTML --private-model /trusted/model.json
"""
import argparse,json,csv,os
from pathlib import Path
P=Path(__file__).resolve().parent
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('scenarios',type=Path)
parser.add_argument('output',type=Path)
parser.add_argument('--private-model',type=Path)
a=parser.parse_args()
os.umask(0o077)
def read(p):
    return json.loads(p.read_text())
def table(s):
    with (P/'results'/s).open(encoding='utf-8-sig') as f:return list(csv.reader(f))[1:]
def embed(d):
    return json.dumps(d,ensure_ascii=False,separators=(',',':'),allow_nan=False).replace('<','\\u003c')
data=read(a.scenarios)
assert len(data['cases'])==6 and all(len(c['grid'])==540 for c in data['cases'])
defs=table('structured_zh.csv')
assert len(defs)==137
diag=read(P/'results/diagnostics.json')
shap=read(P/'results/grouped_shap.json')
data.update(defs=defs,rules=table('rules_zh.csv'),vif={r[0]:r[1:] for r in table('vif.csv')},
            dropped=diag['deleted'],shap={k:v['mean_abs'] for k,v in shap['all_patients'].items()})
m=None
code=''
if a.private_model:
    if a.output.resolve().is_relative_to(P):raise ValueError('Keep the private HTML outside the source tree.')
    m=read(a.private_model)
    assert m['schema']=='sepsis-structured-24h-v1' and set(m['columns'])=={r[2] for r in defs}
    code=(P/'engine.js').read_text()
    for c in data['cases']:c.pop('grid')
template=(P/'website.template.html').read_text()
page=template.replace('/*ENGINE*/',code).replace('/*MODEL*/null',embed(m)).replace('/*DATA*/null',embed(data))
panel=(P/'curve_panel.html').read_text().replace('/*CURVE_DATA*/null',embed(read(P/'results/curves.json')))
page=page.replace('</section>\n</main>', '<article class="pane">'+panel+'</article></section>\n</main>')
assert page.count('id="dcChart"')==1
if not m:assert 'sepsis-structured-24h-v1' not in page and 'forest":' not in page
with a.output.open('x',encoding='utf-8') as f:f.write(page)
print('LOCAL ONLY' if m else 'Synthetic scenarios only',a.output,len(page.encode()))
