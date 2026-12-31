"""Rebuild the net's input in Python from the facts alone and compare; count holders by brute force."""
import sys, itertools, random
from math import comb
import numpy as np
from safetensors.numpy import load_file
from safetensors import safe_open
base=sys.argv[1]; F=load_file(base+'.facts.safetensors'); X=load_file(base+'.input.safetensors')['input']
print(safe_open(base+'.facts.safetensors','np').metadata(), {k:(v.shape,str(v.dtype)) for k,v in F.items()})
suit=lambda c:c//13
pts=lambda c: 1 if suit(c)==HE else 13 if c==QS else 0
# suit order clubs diamonds hearts spades
HE,QS=2,3*13+10; QB,NP1=False,True; WORLDS=int(sys.argv[2])
rnd=random.Random(1); n=len(X); bad=0; checked=0; probs=0; maxerr=0
for i in rnd.sample(range(n),3000):
    me=int(F['seat'][i]); mine=set(F['hand'][i].tolist()); plays=[c for c in F['plays'][i].tolist() if c<255]
    # who led first: the holder of the two of clubs, unknown to us only by name; derive seats from trick winners
    # find a leader for trick one that makes my cards be played by me
    for lead0 in range(4):
        lead=lead0; ok=True; taken=[[] for _ in range(4)]; void=[set() for _ in range(4)]; pen=[False]*4; by=[[] for _ in range(4)]; broken=False; tr=[]
        for t in range(0,len(plays),4):
            tr=plays[t:t+4]
            for j,c in enumerate(tr):
                s=(lead+j)%4; by[s].append(c)
                if (s==me)!=(c in mine): ok=False
                if j==0 and suit(c)==HE and not broken: void[s]|={0,1,3}
                if j and suit(c)!=suit(tr[0]):
                    void[s].add(suit(tr[0]))
                    if t==0 and pts(c): pen[s]=True; void[s]|={0,1}
                if suit(c)==HE or (c==QS and QB): broken=True
            win=max((c for c in tr if suit(c)==suit(tr[0])))
            w=(lead+tr.index(win))%4
            if len(tr)==4: taken[w]+=tr; lead=w; tr=[]
        if ok and (lead+len(tr))%4==me: break
    else: bad+=1; print('no leader fits',i); continue
    hand=sorted(mine-set(by[me])); gone=set(sum(taken,[])); played=set(plays)
    x=np.zeros((52,10),int); rel=lambda s:(s-me)%4
    if not tr:
        nh=[c for c in hand if suit(c)!=HE]; legal=[0] if not plays else hand if broken or not nh else nh
    else:
        f=[c for c in hand if suit(c)==suit(tr[0])]; np_=[c for c in hand if not pts(c)]
        legal=f or ((np_ or hand) if len(plays)<4 and NP1 else hand)
    if legal!=[c for c in F['legal'][i].tolist() if c<255]: bad+=1; print('legal',i); continue
    x[legal,0]=255; x[hand,1]=255
    for c in range(52):
        if c not in gone: x[c,9]={0:0,1:20,13:255}[pts(c)]
    for j,c in enumerate(tr): x[c,4+rel((lead+j)%4)]=255
    if tr: x[max(c for c in tr if suit(c)==suit(tr[0])),8]=255
    glob=[9*sum(map(pts,taken[(me+k)%4])) for k in range(4)]+[255*broken]
    got=X[i][:520].reshape(52,10).astype(int); cols=[0,1,5,6,7,8,9]
    if (got[:,cols]!=x[:,cols]).any() or (X[i][520:]!=glob).any(): bad+=1; print('input',i,np.argwhere(got[:,cols]!=x[:,cols])[:4],X[i][520:],glob)
    # holders: enumerate when few are unseen
    un=[c for c in range(52) if c not in played and c not in hand]
    if len(un)<=12:
        size=[13-len(by[(me+k)%4]) for k in (1,2,3)]; can=lambda k,c: suit(c) not in void[(me+k)%4] and not(pen[(me+k)%4] and not pts(c))
        tot=0; cnt=np.zeros((52,3))
        for a in itertools.combinations(un,size[0]):
            if not all(can(1,c) for c in a): continue
            r=[c for c in un if c not in a]
            for b in itertools.combinations(r,size[1]):
                if not all(can(2,c) for c in b): continue
                d=[c for c in r if c not in b]
                if not all(can(3,c) for c in d): continue
                tot+=1; cnt[list(a),0]+=1; cnt[list(b),1]+=1; cnt[d,2]+=1
        e=np.abs(cnt*255/tot-got[:,2:5]).max(); maxerr=max(maxerr,e); probs+=1
    else:
        e=np.abs(got[un,2:5].sum(1)-255).max(); assert e<=2,(i,e)
        assert got[[c for c in range(52) if c not in un],2:5].sum()==0
    c=F['counts'][i].astype(int); L=len(legal); s=c[:L,:28].sum(1)
    if len(set(s))!=1 or c[L:].any() or (c[:,28]>s[0]).any() or s[0]>WORLDS: bad+=1; print('counts',i)
    checked+=1
print('checked',checked,'bad',bad,'holder tables enumerated',probs,'largest error in 255ths',round(maxerr,3))
print('deals',F['deal'].min(),F['deal'].max(),'distinct',len(np.unique(F['deal'])))
