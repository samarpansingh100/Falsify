"""Synthetic compact-transformer training test, not a model-quality experiment."""
import json,time
from pathlib import Path
import torch
from torch import nn

assert torch.cuda.is_available(), 'CUDA unavailable'
torch.set_num_threads(4)
torch.manual_seed(42)
class Compact(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding=nn.Embedding(30522,768)
        self.encoder=nn.TransformerEncoder(nn.TransformerEncoderLayer(768,12,3072,batch_first=True),6)
        self.head=nn.Linear(768,2)
    def forward(self,x): return self.head(self.encoder(self.embedding(x))[:,0])
m=Compact().cuda().train()
opt=torch.optim.AdamW(m.parameters(),lr=2e-5)
scaler=torch.amp.GradScaler('cuda')
results=[]
before=m.head.weight.detach().clone()
for batch,length in [(4,128),(4,256)]:
    torch.cuda.reset_peak_memory_stats()
    started=time.perf_counter()
    for _ in range(3):
        opt.zero_grad(set_to_none=True)
        x=torch.randint(0,30522,(batch,length),device='cuda')
        y=torch.randint(0,2,(batch,),device='cuda')
        with torch.autocast('cuda',dtype=torch.float16): loss=nn.functional.cross_entropy(m(x),y)
        assert torch.isfinite(loss)
        scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
    torch.cuda.synchronize()
    results.append(dict(batch=batch,tokens=length,steps=3,seconds=time.perf_counter()-started,peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30))
assert not torch.equal(before,m.head.weight.detach()), 'No weight update observed'
result=dict(gpu=torch.cuda.get_device_name(),torch=torch.__version__,cuda=torch.version.cuda,parameters=sum(p.numel() for p in m.parameters()),results=results,synthetic=True)
Path('artifacts/gpu-check.json').write_text(json.dumps(result,indent=2)); print(result)
