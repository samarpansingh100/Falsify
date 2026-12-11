"""Fixed nested development protocol. No validation or final-test evaluation."""
import csv, io, json, zipfile
from pathlib import Path
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold
from threadpoolctl import threadpool_limits
from train import read, digest, purge, model, norm

def threshold(y,p):
    negatives=np.sort(p[y==0])
    # Strictly exceed the quantile to handle ties conservatively.
    return float(np.nextafter(negatives[int(np.ceil(.95*len(negatives)))-1],np.inf))

def summarize(records):
    y=np.array([r[1] for r in records]); pred=np.array([r[2] for r in records])
    return dict(recall=float(pred[y==1].mean()),false_positive_rate=float(pred[y==0].mean()),n=len(y))

def main():
    out=Path('artifacts/nested-v1'); out.mkdir(exist_ok=False)
    manifest={r['review_hash']:r['split'] for r in csv.DictReader(open('artifacts/splits.csv'))}
    rows,_=read(); rows=[r for r in rows if manifest[digest(r['id'])]=='train']
    ids={r['id'] for r in rows}; titles={}
    with zipfile.ZipFile('data/reviews.zip') as z, z.open('public_reviews_dataset_cleaned.csv') as f:
        for r in csv.DictReader(io.TextIOWrapper(f,encoding='utf8')):
            if r['review_id'] in ids: titles[r['review_id']]=set(norm(r['product_title']).split())
    variants=['baseline','masked','blend']
    records={v:[] for v in variants}; folds=[]
    outer=StratifiedGroupKFold(3,shuffle=True,random_state=317)
    for a,b in outer.split(rows,[r['y'] for r in rows],[r['product'] for r in rows]):
        development=[rows[i] for i in a]; test=purge(development,[rows[i] for i in b])
        inner=StratifiedGroupKFold(3,shuffle=True,random_state=19)
        i,j=next(inner.split(development,[r['y'] for r in development],[r['product'] for r in development]))
        fitrows=[development[k] for k in i]; calibration=purge(fitrows,[development[k] for k in j])
        def texts(group,masked):
            return [' '.join(w for w in r['text'].split() if not masked or len(w)<4 or w not in titles[r['id']]) for r in group]
        cp=[]; tp=[]
        for masked in (False,True):
            m=model(.2).fit(texts(fitrows,masked),[r['y'] for r in fitrows])
            cp.append(m.predict_proba(texts(calibration,masked))[:,1]); tp.append(m.predict_proba(texts(test,masked))[:,1])
        cp.append((cp[0]+cp[1])/2); tp.append((tp[0]+tp[1])/2)
        detail={}
        for v,c,p in zip(variants,cp,tp):
            t=threshold(np.array([r['y'] for r in calibration]),c)
            batch=[(r['product'],r['y'],bool(x>=t)) for r,x in zip(test,p)]
            records[v].extend(batch); detail[v]=dict(threshold=t,**summarize(batch))
        folds.append(detail); print(detail,flush=True)
    rng=np.random.default_rng(2026); products=sorted({r[0] for r in records['baseline']})
    deltas={v:[] for v in variants[1:]}
    grouped={v:{p:[r for r in records[v] if r[0]==p] for p in products} for v in variants}
    for _ in range(500):
        selected=rng.choice(products,len(products),replace=True)
        measures={v:summarize([r for p in selected for r in grouped[v][p]]) for v in variants}
        for v in deltas: deltas[v].append([measures[v][k]-measures['baseline'][k] for k in ('recall','false_positive_rate')])
    result=dict(summary={v:summarize(r) for v,r in records.items()},folds=folds,paired_product_bootstrap_delta_95={v:np.quantile(d,[.025,.975],axis=0).tolist() for v,d in deltas.items()},locked_evaluated=False,release_enabled=False)
    (out/'results.json').write_text(json.dumps(result,indent=2)); print(result['summary'])

if __name__=='__main__':
    with threadpool_limits(limits=1): main()
