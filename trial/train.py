"""train.py DIR EPOCHS WIDTH OUT: a small net on the trial data, CPU. Predicts, per card: points still to
come, I win the trick, I shoot the moon, someone else does. Tested on deals never trained on."""
import sys, time, glob
import torch, numpy as np
from torch import nn
from safetensors.torch import load_file, save_file
D,EP,W,OUT=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),sys.argv[4]
DEV=sys.argv[5] if len(sys.argv)>5 else 'cpu'
torch.manual_seed(1); print('torch',torch.__version__,'device',DEV,'threads',torch.get_num_threads())
PTS=torch.arange(26.)
def load(b):
    F=load_file(b+'.facts.safetensors'); X=load_file(b+'.input.safetensors')['input']
    c=F['counts'].float(); n=c[:,0,:28].sum(1).clamp(min=1)[:,None]
    taken=(X[:,520].float()/9)[:,None]
    ep=((c[:,:,:26]*PTS).sum(2)+26*c[:,:,26])/n - taken*(1-c[:,:,27]/n)   # to come; nothing to come if another shoots
    y=torch.stack([ep/26, c[:,:,28]/n, c[:,:,26]/n, c[:,:,27]/n],2)
    s3=((c[:,:,:26]*(26-4*PTS)).sum(2)+78*c[:,:,26]-26*c[:,:,27])/n        # three times the edge
    leg=F['legal'].long(); return X,leg,y,s3/3,F['deal'].long()
def score(p,x):   # edge in points, from the four predictions; linear in them
    taken=(x[:,520:521]*255/9)
    mine=p[...,0]*26+taken*(1-p[...,3])
    return (26-4*mine+156*p[...,2]-52*p[...,3])/3
tr=[load(b[:-len('.facts.safetensors')]) for b in sorted(glob.glob(D+'/train*.facts.safetensors'))]
X,L,Y,S,Dl=[torch.cat(t) for t in zip(*tr)]; del tr
Xt,Lt,Yt,St,Dt=load(D+'/test')
assert not set(Dl.unique().tolist())&set(Dt.unique().tolist()), 'a deal in both'
print('train',len(X),'decisions',len(Dl.unique()),'deals; test',len(Xt),len(Dt.unique()))
# the composed target must equal the counted one
m=Lt!=255; e=(score(Yt,Xt.float()/255)-St)[m].abs().max(); print('score rebuilt from targets, largest error',float(e)); assert e<1e-3
net=nn.Sequential(nn.Linear(525,W),nn.ReLU(),nn.Linear(W,W),nn.ReLU(),nn.Linear(W,208)).to(DEV)
print('weights',sum(p.numel() for p in net.parameters()))
def pred(x,l):
    o=net(x).view(-1,52,4).gather(1,l.clamp(max=51)[:,:,None].expand(-1,-1,4))
    return torch.cat([o[...,:1],torch.sigmoid(o[...,1:])],2)
@torch.no_grad()
def test():
    net.eval(); P=[]
    for i in range(0,len(Xt),8192):
        x=Xt[i:i+8192].to(DEV).float()/255; P.append(score(pred(x,Lt[i:i+8192].to(DEV)),x).cpu())
    p=torch.cat(P); net.train(); mm=~m
    best=St.masked_fill(mm,-99).max(1).values
    pick=p.masked_fill(mm,-99).argmax(1); got=St.gather(1,pick[:,None])[:,0]
    first=torch.zeros_like(pick); r=(St.masked_fill(mm,0).sum(1)/m.sum(1))
    return dict(rmse=float(((p-St)[m]**2).mean().sqrt()), agree=float((got>=best-1e-6).float().mean()), loss=float((best-got).mean()), random_loss=float((best-r).mean()))
print('untrained',test(),flush=True)
B=4096; steps=EP*(len(X)//B); opt=torch.optim.AdamW(net.parameters(),lr=2e-3,weight_decay=1e-4); sch=torch.optim.lr_scheduler.OneCycleLR(opt,3e-3,total_steps=steps,pct_start=.1)
t0=time.time()
for ep in range(EP):
    perm=torch.randperm(len(X)); tot=0; k=0
    for i in range(0,len(X)-B+1,B):
        j=perm[i:i+B]; x=X[j].to(DEV).float()/255; l=L[j].to(DEV); y=Y[j].to(DEV); s=S[j].to(DEV); mk=(l!=255).float()
        p=pred(x,l); n=mk.sum()
        loss=(((score(p,x)-s)/10)**2*mk).sum()/n + ((p[...,0]-y[...,0])**2*10*mk).sum()/n + (nn.functional.binary_cross_entropy(p[...,1:].clamp(1e-6,1-1e-6),y[...,1:],reduction='none').sum(2)*mk).sum()/n*.2
        q=score(p,x)-s; q=q-((q*mk).sum(1)/mk.sum(1))[:,None]   # the choice turns on differences between cards
        loss=loss+((q/2)**2*mk).sum()/n
        opt.zero_grad(); loss.backward(); opt.step(); sch.step(); tot+=loss.item(); k+=1
    print(f'epoch {ep+1} loss {tot/k:.4f} {time.time()-t0:.0f}s',{a:round(b,4) for a,b in test().items()},flush=True)
print('positions a second',round(EP*k*B/(time.time()-t0)))
save_file({f'{n}.{q}':getattr(net[i],q).detach().cpu().contiguous() for n,i in (('l1',0),('l2',2),('l3',4)) for q in ('weight','bias')},OUT)
with torch.no_grad():
    x=Xt[:64].float()/255; save_file({'x':Xt[:64].contiguous(),'legal':Lt[:64].to(torch.uint8).contiguous(),'score':score(pred(x.to(DEV),Lt[:64].to(DEV)),x.to(DEV)).cpu().contiguous()},OUT.replace('.safetensors','.probe.safetensors'))
