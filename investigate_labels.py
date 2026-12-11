"""Development-only feature and label audit with fixed fold comparisons."""
import csv, io, json, zipfile
from collections import Counter
from pathlib import Path
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits
from train import read, digest, purge, model, norm
from improve import stats

def main():
    out=Path('artifacts/investigation-v3'); out.mkdir(exist_ok=True)
    manifest={r['review_hash']:r['split'] for r in csv.DictReader(open('artifacts/splits.csv'))}
    rows,_=read(); rows=[r for r in rows if manifest[digest(r['id'])]=='train']
    ids={r['id'] for r in rows}; meta={}
    with zipfile.ZipFile('data/reviews.zip') as z, z.open('public_reviews_dataset_cleaned.csv') as f:
        for r in csv.DictReader(io.TextIOWrapper(f,encoding='utf8')):
            if r['review_id'] in ids:
                meta[r['review_id']]=r
    audit={str(y):dict(n=sum(r['y']==y for r in rows),years=dict(Counter(r['day'][:4] for r in rows if r['y']==y)),rule_labels=dict(Counter(str((meta[r['id']]['reviewer_labeled_fake'],meta[r['id']]['reviewer_labeled_honest'])) for r in rows if r['y']==y))) for y in (0,1)}
    variants=['baseline','title_masked','consistent_labels','strict_labels']
    results={v:[] for v in variants}
    for a,b in StratifiedGroupKFold(3,shuffle=True,random_state=42).split(rows,[r['y'] for r in rows],[r['product'] for r in rows]):
        tr=[rows[i] for i in a]; va=purge(tr,[rows[i] for i in b])
        for v in variants:
            subset=[r for r in tr if r['day']>='2019-01-01'] if v=='recent_training' else tr
            def text(r):
                if v!='title_masked': return r['text']
                terms=set(norm(meta[r['id']]['product_title']).split())
                return ' '.join(w for w in r['text'].split() if len(w)<4 or w not in terms)
            if v=='consistent_labels': subset=[r for r in subset if not (r['y']==0 and meta[r['id']]['reviewer_labeled_fake']=='1.0')]
            if v=='strict_labels': subset=[r for r in subset if meta[r['id']]['reviewer_labeled_fake' if r['y']==1 else 'reviewer_labeled_honest']=='1.0']
            m=model(.2); kwargs={}
            if v=='product_weighted':
                counts=Counter(r['product'] for r in subset)
                w=np.array([1/np.sqrt(counts[r['product']]) for r in subset]); kwargs['classifier__sample_weight']=w/w.mean()
            m.fit([text(r) for r in subset],[r['y'] for r in subset],**kwargs)
            p=m.predict_proba([text(r) for r in va])[:,1]
            results[v].extend((r['y'],float(pv),r['product']) for r,pv in zip(va,p))
        print('fold complete',flush=True)
    summary={}
    for v,data in results.items():
        y=np.array([x[0] for x in data]); p=np.array([x[1] for x in data])
        # Curves describe development data; these are not deployment thresholds.
        points={}
        for target in (.05,.1):
            t=next((float(t) for t in np.linspace(0,1,1001) if stats(y,p,t)['false_positive_rate']<=target),1.)
            points[str(target)]=dict(threshold=t,**stats(y,p,t))
        summary[v]=dict(low_fpr_auc=roc_auc_score(y,p,max_fpr=.1),points=points)
    (out/'results.json').write_text(json.dumps(dict(label_audit=audit,comparisons=summary,validation_evaluated=False,locked_evaluated=False),indent=2))
    print(json.dumps(summary,indent=2))

if __name__=='__main__':
    with threadpool_limits(limits=1): main()
