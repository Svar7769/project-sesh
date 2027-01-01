import sys; sys.path.insert(0,"."); from reader import *
import random,json,collections
A=Reader(); dev=table("model1_dev"); key=lambda r:r["id"].split(":")[1]; sg={key(r):r for r in dev if r["source"]=="AES"}
E=[r for r in table("model2_dev") if r["source"].startswith("TLA") and key(r) in sg]
known=collections.defaultdict(set)
for r in table("model1_train"):
    for s,w in zip(r["signs"].split(" | "),r["translit"].split()): known[s].add(w)
rows=[]
for r in E:
    m=sg[key(r)]; ws=m["signs"].split(" | "); g=m["translit"].split(); new=sum(w not in known[s] for s,w in zip(ws,g))
    rows.append(dict(id=key(r),signs=[x for w in ws for x in w.split("-")],by_word=ws,translit=m["translit"],english=r["english"],words=len(g),new=new,stage=m["stage"],same=m["translit"].replace("-","")==r["translit"].replace("-","")))
print("lines",len(rows),"same reading in both files",sum(x["same"] for x in rows))
ok=[x for x in rows if "UNK" not in x["signs"]]
simple=[x for x in ok if 3<=x["words"]<=6 and x["new"]==0]; hard=[x for x in ok if x["words"]>=9 and x["new"]>=1]; print("simple to choose from",len(simple),"hard",len(hard))
rng=random.Random(7); T=[dict(x,level="simple") for x in rng.sample(simple,10)]+[dict(x,level="hard") for x in rng.sample(hard,5)]
best,ch=A.transliterate([x["signs"] for x in ok],True); eng=A.translate(best); 
P=dict(zip([x["id"] for x in ok],zip(best,eng))); print("all",len(ok),"lines from signs: BLEU %.1f chrF %.1f"%A.X.score(eng,[x["english"] for x in ok]),"perfect reading",sum(a==x["translit"] for a,x in zip(best,ok)))
import difflib
def right(a,g): return sum(m.size for m in difflib.SequenceMatcher(None,g.split(),a.split(),autojunk=False).get_matching_blocks())
for n,x in enumerate(T,1):
    x["reading"],x["english_model"]=P[x["id"]]; x["words_right"]=right(x["reading"],x["translit"])
    print(f"\n{n}. [{x['level']}] {x['stage']} {x['words_right']}/{x['words']} words, new spellings {x['new']}\n signs {' '.join(x['signs'])}\n right   {x['translit']}\n model   {x['reading']}\n right   {x['english']}\n model   {x['english_model']}")
for l in ("simple","hard"): L=[x for x in T if x["level"]==l]; print(l,"words",sum(x["words_right"] for x in L),"of",sum(x["words"] for x in L),"perfect",sum(x["reading"]==x["translit"] for x in L),"of",len(L))
json.dump(T,open("test_cases.json","w"),ensure_ascii=False,indent=1)
