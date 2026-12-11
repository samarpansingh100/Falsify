import concurrent.futures, pathlib, subprocess, shutil
root=pathlib.Path('data')
url='https://download.pytorch.org/whl/cu118/torch-2.7.1%2Bcu118-cp313-cp313-win_amd64.whl'
def finish(i):
    p=root/f'torch.part{i}'; start=i*176073475; end=min(start+176073474,2817175598)
    for attempt in range(8):
        n=p.stat().st_size if p.exists() else 0
        if n==end-start+1: return
        if n>end-start+1: raise ValueError('Oversized chunk')
        tail=root/f'torch.tail{i}'
        subprocess.run(['curl.exe','-sSfL','--max-time','120','-r',f'{start+n}-{end}','-o',str(tail),url])
        if tail.exists():
            if tail.stat().st_size>end-start+1-n: raise ValueError('Range response too large')
            with p.open('ab') as f,tail.open('rb') as g: shutil.copyfileobj(g,f)
            tail.unlink()
        print(i,p.stat().st_size if p.exists() else 0,flush=True)
    raise RuntimeError('Download retries exhausted')
with concurrent.futures.ThreadPoolExecutor(max_workers=16) as pool: list(pool.map(finish,range(16)))
with (root/'torch-2.7.1+cu118-cp313-cp313-win_amd64.whl').open('wb') as f:
    for i in range(16):
        with (root/f'torch.part{i}').open('rb') as g: shutil.copyfileobj(g,f)
print('Download assembled',flush=True)
