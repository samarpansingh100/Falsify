import numpy as np
from nested import threshold, summarize

def test_threshold_handles_ties_and_ignores_positive_scores():
    y=np.array([0]*100+[1]*10)
    p=np.array([.2]*95+[.8]*5+[.9]*10)
    t=threshold(y,p)
    assert (p[y==0]>=t).mean()<=.05
    p[y==1]=0
    assert threshold(y,p)==t

def test_recall_and_false_positive_denominators():
    r=summarize([('a',1,True),('b',1,False),('c',0,False)])
    assert r['recall']==.5 and r['false_positive_rate']==0
