import csv, json, re
from pathlib import Path
import numpy as np
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import QuantileTransformer
from finetune import evaluate, score, warning_threshold, AutoTokenizer, AutoModelForSequenceClassification
from train import read, digest, purge, fit

def split(rows, fraction, seed):
    a,b=next(GroupShuffleSplit(n_splits=1,test_size=fraction,random_state=seed).split(rows,groups=[r['product'] for r in rows]))
    return [rows[i] for i in a],[rows[i] for i in b]

def main():
    manifest={r['review_hash']:r['split'] for r in csv.DictReader(open('artifacts/splits.csv'))}
    rows,_=read()
    training=[r for r in rows if manifest[digest(r['id'])]=='train']
    validation=[r for r in rows if manifest[digest(r['id'])]=='validation']
    pool,checkpoint=split(training,.2,42)
    checkpoint=purge(pool,checkpoint)
    fitting,calibration=split(pool,.25,71)
    calibration=purge(fitting+checkpoint,calibration)
    groups=[{r['product'] for r in group} for group in (fitting,checkpoint,calibration,validation)]
    assert all(not a.intersection(b) for i,a in enumerate(groups) for b in groups[i+1:])
    assert list(map(len,(fitting,checkpoint,calibration,validation)))==[5040,996,1478,1092]
    prior=Path('artifacts/finetune-v2')
    tok=AutoTokenizer.from_pretrained(prior/'checkpoint')
    bert=AutoModelForSequenceClassification.from_pretrained(prior/'checkpoint').cuda()
    lexical=fit(fitting,.2)
    db,dv=[evaluate(bert,tok,g) for g in (calibration,validation)]
    lb,lv=[lexical.predict_proba([r['text'] for r in g])[:,1] for g in (calibration,validation)]
    cy,vy=[np.array([r['y'] for r in g]) for g in (calibration,validation)]
    ranking=QuantileTransformer(n_quantiles=500,output_distribution='uniform',random_state=42)
    cb=ranking.fit_transform(np.column_stack((db,lb))).mean(axis=1)
    cv=ranking.transform(np.column_stack((dv,lv))).mean(axis=1)
    # Partition products deterministically for descriptive stability checks.
    products=np.array([r['product'] for r in validation])
    buckets=np.array([int(digest(p)[:8],16)%3 for p in products])
    indices=[np.flatnonzero(products==p) for p in sorted(set(products))]
    rng=np.random.default_rng(42)
    resamples=[np.concatenate([indices[i] for i in rng.integers(len(indices),size=len(indices))]) for _ in range(1000)]
    result={}
    for name,cal,val in [('distilbert',db,dv),('lexical',lb,lv),('blend',cb,cv)]:
        t=warning_threshold(cy,cal)
        if name=='distilbert':
            assert int(((vy==0)&(val>=t)).sum())==2
        samples=[score(vy[ix],val[ix],t) for ix in resamples]
        result[name]=dict(threshold=t,calibration=score(cy,cal,t),validation=score(vy,val,t),
            product_buckets=[score(vy[buckets==i],val[buckets==i],t) for i in range(3)],
            intervals={k:np.quantile([m[k] for m in samples],[.025,.975]).tolist() for k in ('recall','false_positive_rate')})
    out=Path('artifacts/v2-error-analysis')
    out.mkdir(exist_ok=False)
    (out/'metrics.json').write_text(json.dumps(result,indent=2))
    prior_cut=json.loads(Path('artifacts/finetune-v1/metrics.json').read_text())['threshold']
    prior_model=AutoModelForSequenceClassification.from_pretrained('artifacts/finetune-v1/checkpoint').cuda()
    prior_scores=evaluate(prior_model,tok,validation)
    errors=[]
    for name,p,t in [('v1',prior_scores,prior_cut),('v2',dv,result['distilbert']['threshold'])]:
        for i in np.flatnonzero((vy==0)&(p>=t)):
            r=validation[i]
            errors.append(dict(run=name,review_hash=digest(r['id']),product_hash=digest(r['product']),score=float(p[i]),text=r['text']))
    (out/'local-errors.json').write_text(json.dumps(errors,indent=2))
if __name__=='__main__': main()
