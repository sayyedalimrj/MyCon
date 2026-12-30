import gzip
"""Exploratory scale sensitivity and review allocation. Python 3.10+ standard library."""
import csv, json, statistics, math, sys
from pathlib import Path
from collections import defaultdict
ROOT=Path(__file__).resolve().parent
MM=(10,20,30,40,50,75,100)
def decide(span,s):
    if not math.isfinite(span) or span<=0 or len(s)!=7 or not all(0<=v<=1 for v in s) or sorted(s)!=list(s):
        raise ValueError('invalid metric span or multiscale coverage')
    # Never exceed the 75 mm reference radius. Clamp below the minimum available bin.
    def radius(k):
        return max([10]+[d for d in MM[:-1] if d*k<=1000*span+1e-8])
    y={str(mm):int(sc>=.5) for mm,sc in zip(MM,s)}
    for k in (4,6,8):
        y['scaled'+str(k)]=y[str(radius(k))]
    y['exclude']=int(span>=.45 and y['75'])
    narrow=s[MM.index(radius(6))]
    ranks={'margin':abs(s[5]-.5),'length':span,'sensitivity':(y['scaled6'],narrow-s[5],abs(s[5]-.5))}
    return y,ranks,radius(6),narrow

def metrics(rows,m):
    counts=[0]*4
    for a in rows:counts[2*a['truth']+a[m]]+=1
    tn,fp,fn,tp=counts
    return dict(n=len(rows),tp=tp,fp=fp,fn=fn,tn=tn,positive=tp+fn,predicted=tp+fp,
                bias=100*(fp-fn)/len(rows),f1=200*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None)
def write(path,a):
    with open(path,'w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=a[0]);w.writeheader();w.writerows(a)
def run(path=ROOT/'data/observations.csv.gz',out=ROOT/'out'):
    out.mkdir(exist_ok=True,parents=True)
    data=defaultdict(lambda:defaultdict(list));records=[];ids=set()
    with (gzip.open if str(path).endswith('.gz') else open)(path,'rt',encoding='utf-8-sig') as f:
        for r in csv.DictReader(f):
            scene=int(r['scene']);name=r['split'];key=(name,scene,r['guid'])
            if key in ids or r['truth'] not in ('0','1'):raise ValueError(key)
            ids.add(key)
            y,ranks,mm,lo=decide(float(r['span_m']),[float(r['s'+str(d)]) for d in MM])
            a=dict(split=name,scene=scene,guid=r['guid'],span_m=r['span_m'],s75=r['s75'],radius=mm,adapted=lo,**y,truth=int(r['truth']))
            a.update({'rank_'+k:v for k,v in ranks.items()})
            data[name][scene].append(a);records.append(a)
    totals=[];scenes=[];review=[];changes=[]
    for group,by in data.items():
        allrows=sum(by.values(),[])
        for m in y:
            block=[]
            for n,rows in sorted(by.items()):
                z=dict(split=group,method=m,scene=n,**metrics(rows,m));scenes.append(z);block.append(z)
            for x1,x2 in zip(block,block[1:]):
                i,j=x1['scene'],x2['scene']
                if {v['guid'] for v in by[i]}!={v['guid'] for v in by[j]}:continue
                delta=x2['positive']-x1['positive'];est=x2['predicted']-x1['predicted']
                changes.append(dict(split=group,method=m,start=i,end=j,n=x1['n'],truth_delta=delta,pred_delta=est,error_pp=100*(est-delta)/x1['n'],reversed=int(delta*est<0),flat_miss=int(delta!=0 and est==0)))
            totals.append(dict(split=group,method=m,scans=len(block),mae=statistics.mean(abs(b['bias']) for b in block),**metrics(allrows,m)))
        # Restrict the queue to frozen positives. Same budget and candidate pool per rule.
        for n,rows in sorted(by.items()):
            pool=[r for r in rows if r['75']]
            fp=sum(1-r['truth'] for r in pool)
            for frac in [5,10,20,30,50]:
                budget=math.floor(len(pool)*frac/100)
                for method in ['margin','length','sensitivity','random_expectation']:
                    if method=='random_expectation':
                        hits=budget*fp/len(pool) if pool else 0
                    else:
                        ordered=sorted(pool,key=lambda a:(a['rank_'+method],a['guid']))
                        hits=sum(1-r['truth'] for r in ordered[:budget])
                        if frac==20:
                            for ix,r in enumerate(ordered,1):r['order_'+method]=ix
                    review.append(dict(split=group,scene=n,method=method,percent=frac,positives=len(pool),false_positives=fp,review_count=budget,flagged_fp=hits,remaining_fp=fp-hits,flagged_tp=budget-hits))
    for a in records:
        for k in ranks:
            del a['rank_'+k]
            a.setdefault('order_'+k,'')
    for name,d in [('scenes',scenes),('summary',totals),('review',review),('changes',changes),('decisions',records)]:write(out/(name+'.csv'),d)
    agg=[]
    for g in data:
        for frac in [5,10,20,30,50]:
            for m in ['margin','length','sensitivity','random_expectation']:
                b=[r for r in review if r['split']==g and r['percent']==frac and r['method']==m]
                agg.append(dict(split=g,percent=frac,method=m,**{k:sum(r[k] for r in b) for k in ['positives','false_positives','review_count','flagged_fp','remaining_fp','flagged_tp']}))
    write(out/'budget.csv',agg)
    (out/'report.json').write_text(json.dumps(dict(metrics=totals,review=agg,scenes=scenes,changes=changes),allow_nan=False))
    for g in data:
        print(g,[(r['method'],round(r['mae'],2),round(r['f1'],2)) for r in totals if r['split']==g])
        print([(r['method'],r['review_count'],round(r['flagged_fp'],1),r['false_positives']) for r in agg if r['split']==g and r['percent']==20])
if __name__=='__main__':run(*map(Path,sys.argv[1:]))
