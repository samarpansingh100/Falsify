"""Training-only tuning; existing validation is a development check, not final evidence."""
import csv
import json
from pathlib import Path
import joblib
import numpy as np
from sklearn.metrics import average_precision_score, confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold
from threadpoolctl import threadpool_limits
from train import read, digest, purge, fit

def stats(y,p,t):
    tn,fp,fn,tp=map(int,confusion_matrix(y,p>=t,labels=[0,1]).ravel())
    return dict(false_positive_rate=fp/max(1,fp+tn),recall=tp/max(1,tp+fn),precision=tp/max(1,tp+fp),false_positives=fp,comparison_count=fp+tn,average_precision=float(average_precision_score(y,p)))

def main():
    out=Path('artifacts/improvement-v1')
    out.mkdir(exist_ok=False)
    manifest={r['review_hash']:r['split'] for r in csv.DictReader(open('artifacts/splits.csv'))}
    rows,_=read()
    train=[r for r in rows if manifest[digest(r['id'])]=='train']
    validation=[r for r in rows if manifest[digest(r['id'])]=='validation']
    candidates=[]
    for c in (.01,.05,.2):
        ys=[]; ps=[]
        for a,b in StratifiedGroupKFold(3,shuffle=True,random_state=42).split(train,[r['y'] for r in train],[r['product'] for r in train]):
            tr=[train[i] for i in a]
            va=purge(tr,[train[i] for i in b])
            model=fit(tr,c)
            ys.extend(r['y'] for r in va)
            ps.extend(model.predict_proba([r['text'] for r in va])[:,1])
        y=np.array(ys); p=np.array(ps)
        # Proposed development constraint, not a validated release criterion.
        thresholds=np.linspace(.5,.95,91)
        t=next((float(t) for t in thresholds if stats(y,p,t)['false_positive_rate']<=.05),1.)
        candidates.append(dict(C=c,threshold=t,oof=stats(y,p,t),default=stats(y,p,.5)))
        print(candidates[-1],flush=True)
    chosen=max(candidates,key=lambda r:r['oof']['recall'])
    model=fit(train,chosen['C'])
    y=np.array([r['y'] for r in validation])
    p=model.predict_proba([r['text'] for r in validation])[:,1]
    baseline=joblib.load('artifacts/baseline.joblib')
    bp=baseline.predict_proba([r['text'] for r in validation])[:,1]
    result=dict(candidates=candidates,chosen=chosen,baseline=stats(y,bp,.5),candidate_default=stats(y,p,.5),candidate_selected=stats(y,p,chosen['threshold']),locked_evaluated=False,release_enabled=False,split_sha256=digest(Path('artifacts/splits.csv').read_text()))
    (out/'metrics.json').write_text(json.dumps(result,indent=2))
    joblib.dump(dict(model=model,threshold=chosen['threshold'],release_enabled=False),out/'candidate.joblib')
    print(result,flush=True)

if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
