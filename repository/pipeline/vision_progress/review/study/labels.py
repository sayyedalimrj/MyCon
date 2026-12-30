"""Reproduce the R8 DINO descriptor intervention with nested training pools and fixed tests."""
from pathlib import Path
import os,sys,json,hashlib,random,csv
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[k]='1'
import numpy as np, cv2
from sklearn.linear_model import LogisticRegression
from evaluate import write,ROOT
def main(kit):
    sys.path.insert(0,str(kit))
    from finish.vision_progress.context import uniform
    from finish.vision_progress.pixel import regions
    cv2.setNumThreads(1)
    def read(f):return json.loads((kit/f).read_text())
    ann=read('regions.json');vis=read('desc90/evaluation.json')
    names=ann['frame'];labels=vis['labels'][:-1];tag=read('pixelout/evaluation.json')['model_sha256']
    h={};z={};X={};Y={}
    for n in names:
        f=kit/'case/rectified'/n
        h[n]=hashlib.sha256(f.read_bytes()).hexdigest()
        z[n]=np.load(kit/'dino_cache'/(tag+'-'+h[n]+'-v1.npy'))
        im=cv2.imread(str(f))
        if n in ann['train']:X[n]=uniform(z[n],im,ann['train'][n],labels,ann['size'])
        else:
            t=regions(im.shape,ann['test'][n],ann['size'],labels)
            Y[n]=(t.shape, np.nonzero(t>=0), t[t>=0])
    assert len(X)==18 and len(Y)==27
    out=[];fits={};memo={};subsets=[]
    for seed in range(10):
        ref=sorted(X);random.Random(1100+seed).shuffle(ref)
        for count in (18,4,8,12) if not seed else (4,8,12):
            mat=np.zeros((6,7),dtype=np.int64);used=[]
            for n,(shape,idx,y) in Y.items():
                key=tuple(sorted(t for t in ref[:count] if h[n]!=h[t] and abs(names[t]-names[n])>90))
                used.append(len(key))
                if (key,n) not in memo:
                    if key not in fits:
                        if key:
                            xx,yy=[np.concatenate(v) for v in zip(*(X[t] for t in key))]
                        fits[key]=LogisticRegression(C=2,class_weight='balanced',max_iter=400).fit(xx,yy) if key and len(np.unique(yy))>=2 else None
                    clf=fits[key]
                    if clf is None:pred=np.full_like(y,6)
                    else:
                        a=z[n]@clf.coef_.T+clf.intercept_
                        logits=cv2.resize(a,shape[::-1]).reshape(*shape,-1)[idx]
                        if len(clf.classes_)==2:logits=np.column_stack([np.zeros(len(y)),logits])
                        p=np.exp(logits-logits.max(-1,keepdims=True));p/=p.sum(-1,keepdims=True)
                        pred=clf.classes_[p.argmax(-1)].copy();pred[p.max(-1)<.55]=6
                    memo[key,n]=np.bincount(y.astype(int)*7+pred,minlength=42).reshape(6,7)
                mat+=memo[key,n]
            if count==18: np.testing.assert_array_equal(mat,vis['confusion'])
            iou=mat.diagonal()/(mat.sum(1)+mat.sum(0)[:6]-mat.diagonal())
            out.append(dict(seed=1100+seed,reference_pool=count,min_used=min(used),max_used=max(used),miou=100*iou.mean(),**dict(zip(labels,100*iou))))
            subsets.append(dict(seed=1100+seed,pool=count,refs=ref[:count],confusion=mat.tolist()))
            print(seed,count,round(100*iou.mean(),2),flush=True)
            write(ROOT/'out/labels.csv',out)
            (ROOT/'out/subsets.json').write_text(json.dumps(subsets))
if __name__=='__main__':main(Path(sys.argv[1]).resolve())
