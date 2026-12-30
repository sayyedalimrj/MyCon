import gzip
"""Paired sensitivity bounds, no dependency beyond Python 3.10+."""
from evaluate import ROOT,write,MM
from collections import defaultdict
import csv, json, itertools
def read(p):
    with (gzip.open if str(p).endswith('.gz') else open)(p,'rt',encoding='utf-8-sig') as f:return list(csv.DictReader(f))

def bounds(left,right,radii=(50,75,100)):
    if not left or left.keys()!=right.keys():raise ValueError('incompatible members')
    if not radii or not set(radii)<=set(MM):raise ValueError('unsupported grid')
    lo=hi=indlo=indhi=nom=0
    for g in sorted(left):
        def calls(s):
            return [int(float(s[g]['s'+str(d)])>=.5) for d in radii]
        a=calls(left);b=calls(right)
        delta=[y-x for x,y in zip(a,b)]
        lo+=min(delta);hi+=max(delta)
        indlo+=min(b)-max(a);indhi+=max(b)-min(a)
        nom+=int(float(right[g]['s75'])>=.5)-int(float(left[g]['s75'])>=.5)
    assert indlo<=lo<=hi<=indhi
    if 75 in radii:assert lo<=nom<=hi
    return dict(n=len(left),fixed=nom,paired_lo=lo,paired_hi=hi,ind_lo=indlo,ind_hi=indhi)

def sign(x):return int(x>0)-int(x<0)
def direction(a,b):
    if a>b:raise ValueError('bounds')
    if a>0:return 1
    if b<0:return -1
    return None

def pairs(scans):
    groups=defaultdict(list)
    for r in scans:groups[r['split']].append(r)
    for name,b in groups.items():
        b.sort(key=lambda t:int(t['scene']))
        for i,j in zip(b,b[1:]):
            if i['pm']==j['pm']:yield 'repeat',i,j
        if name=='dev':continue
        for sensor in sorted({s['method'] for s in b}):
            s=[r for r in b if r['method']==sensor]
            for i,j in zip(s,s[1:]):
                if int(j['pm'])==int(i['pm'])+1:yield 'stage',i,j

def run(root=ROOT):
    data=defaultdict(dict)
    for a in read(root/'data/observations.csv.gz'):
        batch=data[a['split'],a['scene']]
        if a['guid'] in batch:raise ValueError('duplicate key')
        batch[a['guid']]=a
    results=[];excluded=[]
    for typ,a,b in pairs(read(root/'data/scans.csv')):
        g=a['split'];i=a['scene'];j=b['scene'];l=data[g,i];r=data[g,j]
        if l.keys()!=r.keys():
            excluded.append(dict(split=g,start=i,end=j,reason='different object sets'))
            continue
        for k,radii in [('primary',(50,75,100)),('wide',(40,50,75,100)),('full',MM)]:
            p=bounds(l,r,radii)
            gt=sum(int(v['truth']) for v in r.values())-sum(int(v['truth']) for v in l.values())
            results.append(dict(split=g,kind=typ,grid=k,start=i,end=j,pm1=a['pm'],pm2=b['pm'],sensor=a['method'],**p,reference=gt,paired=direction(p['paired_lo'],p['paired_hi']),ind=direction(p['ind_lo'],p['ind_hi']),nominal=sign(p['fixed']) or None))
    s=[]
    for grid in ('primary','wide','full'):
        for typ in ('stage','repeat'):
            rows=[r for r in results if r['grid']==grid and r['kind']==typ]
            for m in ['nominal','ind','paired']:
                calls=[a for a in rows if a[m] is not None]
                s.append(dict(grid=grid,kind=typ,method=m,n=len(rows),calls=len(calls),withheld=len(rows)-len(calls),wrong=sum(a[m]!=sign(a['reference']) for a in calls),reversals=sum(a[m]*a['reference']<0 for a in calls)))
    write(root/'out/pairs.csv',results);write(root/'out/pair_summary.csv',s)
    (root/'out/temporal.json').write_text(json.dumps(dict(pairs=results,summary=s,excluded=excluded)))
    print(excluded)
if __name__=='__main__':run()
