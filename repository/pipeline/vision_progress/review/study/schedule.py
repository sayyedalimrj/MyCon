"""Reconcile evidence to 100 weighted points. Preserve all original task status fields."""
from pathlib import Path
import math,csv,xml.etree.ElementTree as ET,json
from collections import defaultdict
from evaluate import ROOT,write
from paired import read
NS='{http://schemas.microsoft.com/project}'
ET.register_namespace('', NS[1:-1])
def ledger(activity,parts):
    wid=float(activity['activity_weight'])
    if not math.isfinite(wid) or wid<0 or not parts: raise ValueError('weight or unlinked activity')
    s=defaultdict(float)
    for row in parts:
        d,v,h,c=[float(row[k]) for k in ('design_m2','visible_m2','supported_m2','conflict_m2')]
        if not (0<d<math.inf and min(v,h,c)>=0 and h+c<=v+1e-8 and v<=d+1e-8): raise ValueError('surface partition')
        s['area']+=d
        if row['mapped']=='False':
            if h or c:raise ValueError('unmapped material received credit')
            s['unmapped']+=d
        elif row['mapped']=='True':
            s['blind']+=d-v;s['disputed']+=c;s['inconclusive']+=v-h-c;s['supported']+=h
        else:raise ValueError('mapping state')
    r={k:wid*s[k]/s['area'] for k in ['unmapped','blind','disputed','inconclusive','supported']}
    if abs(sum(r.values())-wid)>1e-7: raise ValueError('unbalanced weights')
    return dict(id=activity['activity_id'],name=activity['activity_name'],weight=wid,area=s['area'],evidence_m2=s['supported'],evidence_pct=100*s['supported']/s['area'] if s['supported'] else None,**r)
def review_xml(src,dest,rows):
    if Path(src).resolve()==Path(dest).resolve():raise ValueError('use a new path')
    root=ET.parse(src).getroot()
    field='188743769'
    if any(v.text==field for v in root.iter(NS+'FieldID')):raise ValueError('Number3 in use')
    def put(p,k,v):ET.SubElement(p,NS+k).text=str(v)
    def audit(tree):
        return [(n.get('id'),n.tag,n.text) for task in tree.find(NS+'Tasks') for n in task.iter() if n.tag not in {NS+k for k in ['ExtendedAttribute','FieldID','Value','Notes','Task']}]
    before=audit(root)
    root.find(NS+'Name').text=Path(dest).name
    root.find(NS+'Title').text='MyCON R4 | شواهد تصویری آزمایشی برای بازبینی'
    att=ET.SubElement(root.find(NS+'ExtendedAttributes'),NS+'ExtendedAttribute')
    for k,v in [('FieldID',field),('FieldName','Number3'),('Alias','Image evidence % - REVIEW ONLY')]:put(att,k,v)
    pending={r['id']:r for r in rows}
    if len(pending)!=len(rows):raise ValueError('duplicate activity')
    for t in root.find(NS+'Tasks'):
        key,=[e.findtext(NS+'Value') for e in t.findall(NS+'ExtendedAttribute') if e.findtext(NS+'FieldID')=='188743731']
        r=pending.pop(key);v=r['evidence_pct']
        notes=t.find(NS+'Notes')
        if notes is None:raise ValueError('baseline must include task notes')
        notes.text=(notes.text or '')+'\n'+('سهم سطح دارای شاهد تصویری %.3f%%، نیازمند بررسی میدانی'%v if v is not None else 'ردهٔ معنایی پوشش ندارد' if r['unmapped'] else 'شاهد کافی در دسترس نیست')
        if v is not None:
            e=ET.SubElement(t,NS+'ExtendedAttribute')
            put(e,'FieldID',field);put(e,'Value',f'{v:.8f}')
    if pending:raise ValueError('task mismatch')
    ET.ElementTree(root).write(dest,encoding='utf-8',xml_declaration=True)
    if audit(ET.parse(dest).getroot())!=before:raise ValueError('unexpected status edit')
def run(root=ROOT):
    data=root/'data';out=root/'out'
    parts=read(data/'elements.csv');acts=read(data/'schedule.csv')
    if len({r['guid'] for r in parts})!=len(parts) or {r['activity'] for r in parts}!={a['activity_id'] for a in acts}:raise ValueError('unexpected or duplicate product')
    rows=[ledger(a,[r for r in parts if r['activity']==a['activity_id']]) for a in acts]
    if abs(sum(a['weight'] for a in rows)-100)>1e-6:raise ValueError('expected percentage weights')
    write(out/'ledger.csv',rows)
    summary={k:sum(r[k] for r in rows) for k in ['supported','unmapped','blind','disputed','inconclusive']}
    (out/'ledger.json').write_text(json.dumps(dict(summary=summary,activities=rows),ensure_ascii=False))
    review_xml(data/'baseline.xml',out/'MyCON_Review_R4.xml',rows)
    print(summary)
if __name__=='__main__':run()
