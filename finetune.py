"""GPU fine-tuning experiment. Never reads locked examples into training or evaluation."""
import csv, json, random, time
from pathlib import Path
import joblib, numpy as np, torch
from sklearn.metrics import average_precision_score, confusion_matrix
from sklearn.model_selection import GroupShuffleSplit
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from train import read, digest, purge
from scipy.stats import binom

MODEL='distilbert/distilbert-base-uncased'
OUT=Path('artifacts/finetune-v2')

def warning_threshold(labels, scores):
    """Maximize calibration recall under the fixed 3% empirical budget."""
    negative = np.sort(scores[labels == 0])
    if not len(negative):
        raise ValueError("Threshold selection requires negative examples")
    # Under independent negatives, this order statistic gives a one-sided
    # tolerance bound. Product dependence limits that interpretation.
    allowed = -1
    for count in range(int(.03 * len(negative)) + 1):
        if binom.cdf(count, len(negative), .05) <= .05:
            allowed = count
    if allowed < 0:
        return 1.0 + np.finfo(float).eps
    return float(np.nextafter(negative[len(negative) - allowed - 1], np.inf))
def evaluate(model,tokenizer,rows,batch=16):
    model.eval(); scores=[]
    with torch.no_grad():
        for i in range(0,len(rows),batch):
            part=rows[i:i+batch]
            x=tokenizer([r['text'] for r in part],padding=True,truncation=True,max_length=128,return_tensors='pt').to('cuda')
            with torch.autocast('cuda',dtype=torch.float16): logits=model(**x).logits
            scores.extend(torch.softmax(logits.float(),-1)[:,1].cpu().tolist())
    return np.array(scores)
def score(y,p,t):
    tn,fp,fn,tp=map(int,confusion_matrix(y,p>=t,labels=[0,1]).ravel())
    return dict(recall=tp/(tp+fn),false_positive_rate=fp/(fp+tn),precision=tp/max(1,tp+fp),average_precision=float(average_precision_score(y,p)),false_positives=fp,comparisons=fp+tn)
def main():
    assert torch.cuda.is_available()
    random.seed(42); np.random.seed(42); torch.manual_seed(42); torch.cuda.manual_seed_all(42)
    OUT.mkdir(exist_ok=False,parents=True)
    manifest={r['review_hash']:r['split'] for r in csv.DictReader(open('artifacts/splits.csv'))}
    rows,_=read(); train=[r for r in rows if manifest[digest(r['id'])]=='train']
    validation=[r for r in rows if manifest[digest(r['id'])]=='validation']
    a,b=next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=42).split(train,[r['y'] for r in train],[r['product'] for r in train]))
    fitrows=[train[i] for i in a]; selection=purge(fitrows,[train[i] for i in b])
    a,b=next(GroupShuffleSplit(n_splits=1,test_size=.25,random_state=71).split(
        fitrows, groups=[r['product'] for r in fitrows]))
    threshold_rows=[fitrows[i] for i in b]
    fitrows=[fitrows[i] for i in a]
    threshold_rows=purge(fitrows + selection,threshold_rows)
    assert set(r['product'] for r in fitrows).isdisjoint(r['product'] for r in selection)
    tokenizer=AutoTokenizer.from_pretrained(MODEL)
    model=AutoModelForSequenceClassification.from_pretrained(MODEL,num_labels=2).to('cuda')
    optimizer=torch.optim.AdamW(model.parameters(),lr=2e-5,weight_decay=.01)
    scaler=torch.amp.GradScaler('cuda')
    losses=[]; best=-1; patience=0; started=time.time()
    for epoch in range(3):
        model.train(); order=np.random.permutation(len(fitrows)); total=0; optimizer.zero_grad(set_to_none=True)
        for step,start in enumerate(range(0,len(order),4)):
            part=[fitrows[i] for i in order[start:start+4]]
            x=tokenizer([r['text'] for r in part],padding=True,truncation=True,max_length=128,return_tensors='pt').to('cuda')
            y=torch.tensor([r['y'] for r in part],device='cuda')
            with torch.autocast('cuda',dtype=torch.float16): loss=model(**x,labels=y).loss/4
            scaler.scale(loss).backward(); total+=float(loss.detach())*4
            if (step+1)%4==0 or start+4>=len(order):
                scaler.unscale_(optimizer); torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                scaler.step(optimizer); scaler.update(); optimizer.zero_grad(set_to_none=True)
        p=evaluate(model,tokenizer,selection); truth=np.array([r['y'] for r in selection]); ap=average_precision_score(truth,p)
        losses.append(dict(epoch=epoch+1,train_loss=total/len(fitrows),selection_ap=float(ap)))
        print(losses[-1],flush=True)
        if ap>best+.002:
            best=ap; patience=0; model.save_pretrained(OUT/'checkpoint'); tokenizer.save_pretrained(OUT/'checkpoint')
        else:
            patience+=1
            if patience>=1: break
    model=AutoModelForSequenceClassification.from_pretrained(OUT/'checkpoint').to('cuda')
    p=evaluate(model,tokenizer,threshold_rows); truth=np.array([r['y'] for r in threshold_rows])
    t=warning_threshold(truth,p)
    vp=evaluate(model,tokenizer,validation); vy=np.array([r['y'] for r in validation])
    baseline=joblib.load('artifacts/baseline.joblib'); bp=baseline.predict_proba([r['text'] for r in validation])[:,1]
    result=dict(model=MODEL,epochs=losses,fit_count=len(fitrows),selection_count=len(selection),validation_count=len(validation),threshold=t,threshold_selection=score(truth,p,t),threshold_count=len(threshold_rows),validation=score(vy,vp,t),baseline_validation_at_previous_threshold=score(vy,bp,.5),gpu=torch.cuda.get_device_name(),peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30,seconds=time.time()-started,locked_evaluated=False,release_enabled=False)
    (OUT/'metrics.json').write_text(json.dumps(result,indent=2)); print(result,flush=True)
if __name__=='__main__': main()
