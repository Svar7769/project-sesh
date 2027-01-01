
import sys,os,json,random,collections,contextlib,difflib,math,time
sys.path[:0]=["..",".","helpers","app"]
import torch; torch.set_num_threads(6)
import ramses_transliterator as R, picker_lists as K
import picker_lists, numpy as np
for M in (R,K):
    M.DEVICE="cpu"
    if hasattr(M,"fast"): M.fast=contextlib.nullcontext
import night_tools as N
from evidence import Evidence
train,dev=N.rows("model1_train",True),N.rows("model1_dev")
sp=collections.defaultdict(collections.Counter)
for r in train:
    for g,w in zip(r.words,r.translit.split()):
        if "UNK" not in g: sp[w]["-".join(g)]+=1
E=Evidence({w:dict(c) for w,c in sp.items()})
ok=tot=0
for r in dev[:800]:
    if "UNK" in r.signs or len(r.words)!=len(r.translit.split()): continue
    cut=[]; a=0
    for g in r.words: cut.append((a,a+len(g))); a+=len(g)
    m=E.match(r.translit.split(),r.signs); ok+=sum(x==y for x,y in zip(m,cut)); tot+=len(cut)
print("signs given to the right word",ok,"of",tot,"%.1f%%"%(100*ok/tot),flush=True)
V=R.Vocabulary.from_lines([([s for s in r.signs if s!="UNK"],r.translit,None) for r in train]); m=R.new_model(V,dict(size=512,layers=6,heads=8,dropout=0.3)); m.load_state_dict(torch.load("../.cache/m1/f_large1.pt",map_location="cpu")); m.eval()
pick=[r for r in random.Random(3).sample(dev,900) if len(r.signs)<=60 and "UNK" not in r.signs][:600]; t=time.time()
A=K.best_answers(m,V,[r.signs for r in pick],8); print("read in %.0f s"%(time.time()-t),flush=True)
def shares(ans):
    s=[p*(len(t)+1) for t,p in ans]; top=max(s); p=[math.exp(x-top) for x in s]; z=sum(p); best=ans[0][0].split(); out=[0]*len(best)
    for (t,_),q in zip(ans,p):
        for b in difflib.SequenceMatcher(None,best,t.split(),False).get_matching_blocks():
            for i in range(b.size): out[b.a+i]+=q/z
    return best,out
rows=[]
for n,(r,a) in enumerate(zip(pick,A)):
    w,sh=shares(a); right=[False]*len(w)
    for b in difflib.SequenceMatcher(None,r.translit.split(),w,False).get_matching_blocks():
        for i in range(b.size): right[b.b+i]=True
    for x,s,(p,q),g in zip(w,sh,E.match(w,r.signs),right): i=E.about(x,r.signs[p:q]); rows.append(dict(line=n,text=r.text,word=x,share=s,right=g,signs=r.signs[p:q],**i))
json.dump(rows,open("evidence_rows.json","w"),ensure_ascii=False)
print("words",len(rows),"right %.1f%%"%(100*np.mean([x["right"] for x in rows])))
def tell(name,f):
    c=collections.defaultdict(list)
    for x in rows: c[f(x)].append(x["right"])
    print("\n"+name); [print(f"  {k}: {len(v)} words, right {100*np.mean(v):.0f}%") for k,v in sorted(c.items(),key=lambda x:str(x[0]))]
b=lambda s:"a under 60%" if s<.6 else "b 60-90%" if s<.9 else "c 90-98%" if s<.98 else "d over 98%"
e=lambda x:"0 word never seen" if not x["known"] else "1 word known, not with these signs" if not x["seen"] else "2 seen, but usually read otherwise" if x["seen"]/x["of"]<.5 else "3 seen 1-4 times" if x["seen"]<5 else "4 seen 5+ times"
tell("how sure the model is",lambda x:b(x["share"])); tell("what the database says",e); tell("both",lambda x:(e(x),b(x["share"])))
