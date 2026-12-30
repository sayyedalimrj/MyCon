"""Score independently measured quantities for two dated visits, without schedule edits."""
from datetime import date
from pathlib import Path
import math,sys,statistics,json
from paired import read
from evaluate import ROOT,write
def score(rows,epsilon_pp):
    if not math.isfinite(epsilon_pp) or epsilon_pp<0:raise ValueError('invalid pre-set neutral band')
    seen=set();values=[];dates=set()
    for r in rows:
        k=r['activity_id'].strip()
        if not k or k in seen: raise ValueError('invalid activity')
        seen.add(k)
        a,b=[date.fromisoformat(r['date_'+x]) for x in ('1','2')]
        if a>=b:raise ValueError(k+' dates')
        dates.add((a,b))
        if not all(r[x].strip() for x in ['unit','source_1','source_2','accepted_by']):raise ValueError(k+' missing independent reference')
        target=float(r['design_qty'])
        if not math.isfinite(target) or target<=0:raise ValueError(k+' denominator')
        ref=[100*float(r['reference_qty_'+x])/target for x in ('1','2')]
        pred=[float(r['pred_pct_'+x]) if r['pred_pct_'+x].strip() else None for x in ('1','2')]
        if not all(0<=v<=100 for v in ref+pred if v is not None):raise ValueError(k+' range')
        def direction(v):return 0 if abs(v)<=epsilon_pp else (1 if v>0 else -1)
        if None not in pred:
            delta=ref[1]-ref[0];est=pred[1]-pred[0]
            values.append(dict(activity=k,absolute_t1=abs(pred[0]-ref[0]),absolute_t2=abs(pred[1]-ref[1]),delta_error=abs(est-delta),direction_ok=direction(delta)==direction(est),truth_class=direction(delta)))
    if not seen or len(dates)!=1:raise ValueError('one shared date pair required')
    fields=['absolute_t1','absolute_t2','delta_error','direction_ok']
    return dict(total=len(seen),paired=len(values),abstentions=len(seen)-len(values),coverage=len(values)/len(seen),epsilon_pp=epsilon_pp,means={f:statistics.mean(v[f] for v in values) if values else None for f in fields},evaluated=values)
if __name__=='__main__':
    if len(sys.argv)==1:
        blank={s:'' for s in 'unit design_qty date_1 reference_qty_1 source_1 date_2 reference_qty_2 source_2 accepted_by pred_pct_1 pred_pct_2'.split()}
        path=ROOT/'field_template.csv'
        if path.exists():raise FileExistsError(path)
        write(path,[dict(activity_id=r['activity_id'],name=r['activity_name'],**blank) for r in read(ROOT/'data/schedule.csv')])
    else:print(json.dumps(score(read(sys.argv[1]),float(sys.argv[2])),ensure_ascii=False,indent=2))
