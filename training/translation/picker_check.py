
import json,random,time,math,numpy as np,torch; import picker as P, ramses_transliterator as R; from picker import *
rows=load_lists([f"picker/lists_part_{p+1}.jsonl" for p in range(4)],"picker/wrong.json"); lines=other_lines("../.cache/aes_tla")
for r in rows: r["longest"]=max(len(t) for t,_ in r["answers"])+2
rows=[r for r in rows if r["longest"]<=250]; keys=sorted({tuple(r["signs"]) for r in rows}); random.Random(0).shuffle(keys); K_=set(keys[:int(.05*len(keys))])
aside=[r for r in rows if tuple(r["signs"]) in K_]; learn=[r for r in rows if tuple(r["signs"]) not in K_ and min(r["wrong"])!=max(r["wrong"])]
sv=torch.load("picker/picker.pt"); V=R.Vocabulary(sv["signs"],sv["letters"]); c=dict(P.CONFIG); began=time.time()
@torch.no_grad()
def look(n,L):
    n.eval(); o=[]; sp=[]
    for g in groups_of(L,random.Random(0),40000):
        s=tensors(g,V); f=n.from_model(s[2],s[3]); x=n(*s)-f; sp+=x.std(1).tolist(); o+=[(r["wrong"][i]==0,r["wrong"][j]==0) for r,i,j in zip(g,x.argmax(1).tolist(),(x+f).argmax(1).tolist())]
    o=np.array(o); return f"alone {100*o[:,0].mean():.1f}, together {100*o[:,1].mean():.1f}, spread {np.mean(sp):.2f}"
def go(name,drop,L,rounds,rate=3e-4,warm=True):
    torch.manual_seed(1); rng=random.Random(1); cc=dict(c,dropout=drop); n=Picker(len(V.signs)+4,len(V.letters)+4,cc).to(DEVICE)
    if warm: warm_up(n,V,lines,dict(cc,warmup_rounds=10),rng,lambda t:print(name,t,flush=True))
    rest=[p for k,p in n.named_parameters() if k!="weights"]; o=torch.optim.AdamW([dict(params=rest),dict(params=[n.weights],weight_decay=0.0)],lr=rate); total=rounds*len(groups_of(L,random.Random(0),c["letters_per_batch"])); k=0; few=random.Random(1).sample(L,2000)
    for e in range(1,rounds+1):
        n.train(); tot=0; G=groups_of(L,rng,c["letters_per_batch"])
        for g in G:
            k+=1; w=torch.tensor([r["wrong"] for r in g],device=DEVICE,dtype=torch.float); q=(-(w-w.min(1,keepdim=True).values)/.5).softmax(1); s=n(*tensors(g,V,rng,.05)); l=-(q*s.log_softmax(1)).sum(1).mean()
            for z,m in zip(o.param_groups,(1,30)): z["lr"]=rate*m*max(1e-4,min(k/500,.5*(1+math.cos(math.pi*min(1,k/total)))))
            o.zero_grad(); l.backward(); torch.nn.utils.clip_grad_norm_(rest,1.0); o.step(); tot+=l.detach()
        print(f"[{name}] round {e}/{rounds} loss {float(tot)/len(G):.3f} | kept aside: {look(n,aside)} | learned: {look(n,few)} | {(time.time()-began)/60:.0f} min",flush=True)
print("kept aside: first answer %.1f, best possible %.1f; lists %d"%(100*np.mean([r["wrong"][0]==0 for r in aside]),100*np.mean([min(r["wrong"])==0 for r in aside]),len(learn)))
go("no dropout",0.0,learn,8)
go("dropout 0.1",0.1,learn,5)
