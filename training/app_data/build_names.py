"""How known_names.json was made. Lists: names_source.json (from the AED dictionary, with English explanations).
build() needs S (the AES sentences), rows (our lines) and testt (ids of the test texts, which are left out)."""
import collections, json, os, re
from known import key
_d = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "names_source.json"), encoding="utf-8"))
QUEENS, K2, GODS, EXTRA, D = _d["queens"], _d["kings"], _d["gods"], _d["extra"], _d["dictionary_gods"]
MAP = {'Amenophis': 'Amenhotep', 'Thutmosis': 'Thutmose', 'Tuthmosis': 'Thutmose', 'Sesostris': 'Senusret', 'Sethos': 'Seti', 'Ramses': 'Ramesses', 'Echnaton': 'Akhenaten', 'Tutanchamuns': 'Tutankhamun', 'Tutanchamun': 'Tutankhamun', 'Haremhab': 'Horemheb', 'Hatschepsut': 'Hatshepsut', 'Scheschonk': 'Shoshenq', 'Sheshonq': 'Shoshenq', 'Schabaka': 'Shabaka', 'Psammetich': 'Psamtik', 'Ptolemaios': 'Ptolemy', 'Kleopatra': 'Cleopatra', 'Kambyses': 'Cambyses', 'Cheops': 'Khufu', 'Chephren': 'Khafre', 'Mycerinus': 'Menkaure', 'Mykerinos': 'Menkaure', 'Snofru': 'Sneferu', 'Inyotef': 'Intef', 'Antef': 'Intef', 'Phiops': 'Pepi', 'Sahure': 'Sahure', 'Nektanebos': 'Nectanebo', 'Necho': 'Necho', 'Osorkon': 'Osorkon', 'Takelot': 'Takelot', 'Pianchi': 'Piye', 'Alexander': 'Alexander', 'Djedkare-Asosi': 'Djedkare Isesi', 'Djedkare-Isesi': 'Djedkare Isesi'}
def explain(orth,e,g):
    t=e or g
    if not e:
        for a,b in TYPE.items(): t=t.replace(a,b+' of' )
        t=re.sub(r"(\w)'",r'\1',t); t=re.sub(r"\b(Pepi|Merenre|Teti|Mentuhotep|Amenemhet|Amenemhat|Sesostri|Tutanchamun|Kamose|Ahmose|Schabaka|Haremhab)s\b",lambda m:{'Sesostri':'Sesostris'}.get(m[1],m[1]),t); t=t.replace('u. a.','and others').replace('u.a.','and others').replace(' und ',' and ').replace('der ','').replace('(?)','')
    t=en(t).strip().strip('[]').replace(']; [','; ').replace('Horus-name','Horus name').replace('Nebty-name','Two Ladies name').replace('throne-name','throne name').replace('Gold Horus-name','Golden Horus name').replace('Amenemhet','Amenemhat'); t=re.sub(r'\b([IVX]+)\.',r'\1',t); return re.sub(r'\s+',' ',t).strip()


def tidy(t):
    for a,b in ((' of von ',' of '),('(2) ',''),('Intefs V','Intef V'),('Khafres','Khafre'),('Aspeltas','Aspelta'),('(Kurzform)','(short form)'),('ewig lebt, geliebt von','living forever, beloved of'),('(Gottesgemahlin)',"(God's Wife of Amun)"),('(Ptol. ','(Ptolemy '),('Thron- and personal name','throne and personal name'),('Cheti','Khety'),('stong','strong'),('Tuthmosis','Thutmose')): t=t.replace(a,b)
    return re.sub(r'Amenhotep IV\b(?! \()','Amenhotep IV (Akhenaten)',t)


def build(skip=set()):
    tg=collections.defaultdict(collections.Counter)
    for v in S.values():
        if v['text'] in testt or v['text'] in skip: continue
        for t_ in v['token']: tg[key(t_['written_form'])][t_.get('name') or t_.get('pos') or 'none']+=1
    NM={}
    def put(orth,kind,who,force=None):
        k=key(orth)
        if len(k)<2 or k in NM: return
        c=tg.get(k,{}); n=sum(c.values()); good=sum(c.get(x,0) for x in(('gods_name','epitheton_title') if kind=='god' else ('kings_name',))); share=good/n if n else 1.0
        if kind=='god' and n==0 and force is None: return
        if share<.3 and force is None: return
        if n<3 and len(k)<5 and force is None: return
        NM[k]=dict(kind=kind,who=who,sure=bool(share>=.8 if force is None else force))
    for o_,(w,f0) in QUEENS.items(): put(o_,'queen',w,f0)
    for o_,w,_ in K2:
        if o_!='_' : put(o_,'king',tidy(w))
    for l in GODS.split('\n'): a,b=l.split('|'); put(a,'god',b)
    for d in D:
        if d[2]=='gods_name' and d[3] and not re.search(r'^\[|\?',d[3]): put(d[1],'god',d[3][:90])
    SG=collections.defaultdict(collections.Counter)
    for v in S.values():
        if v['text'] in testt or v['text'] in skip: continue
        for t_ in v['token']:
            if t_.get('hiero') and t_.get('name')=='kings_name' and key(t_['written_form']) in NM: SG[' '.join(x for x in re.split(r'[-\s:*]+',t_['hiero']) if x)][key(t_['written_form'])]+=1
    other=collections.Counter()
    for r in rows:
        if r['text_id'] in skip and r['text_id']: continue
        g_=[' '.join(x for x in re.split(r'[-\s]+',y) if x) for y in r['signs'].split('|')]; w=r['translit'].split()
        if len(g_)!=len(w): continue
        for a1,b1 in zip(g_,w):
            k=key(b1)
            if k in NM and NM[k]['kind'] in('king','queen'): SG[a1][k]+=1
            else: other[a1]+=1
    SGN={s_:c.most_common(1)[0][0] for s_,c in SG.items() if len(s_.split())>=3 and 'UNK' not in s_ and other[s_]*4<=sum(c.values()) and c.most_common(1)[0][1]/sum(c.values())>=.7}
    for q in ('F35 X1 M17 D21 Z4','F35 X1 M17 D21 Z4A','F35 M17 X1 D21 Z4','F35 M17 X1 D21 Z4A','F35 X1 M17 M17 D21','F35 M17 D21 Z4','F35 M17 D21 Z4A'): SGN.setdefault(q,key('nfrt-jry'))
    for z4 in('Z4','Z4A'):
        for q in (f'G14 X1 F35 M17 X1 D21 {z4} N35 N36 X1',f'F35 X1 M17 D21 {z4} N36 X1 N35 G14 X1',f'F35 M17 X1 D21 {z4} G14 X1 N36 N35 X1',f'G14 X1 F35 X1 M17 D21 {z4} N36 X1 N35'): SGN[q]=key('nfrt-jry-mrt-n-mwt')
    return dict(names=NM,signs=SGN)


def build2(skip=set()):
    b=build(skip)
    for o_,w,kind in EXTRA: b['names'][key(o_)]=dict(kind=kind,who=w,sure=False)
    return b


def clean_names(b):
    n=b['names']
    for k,h in n.items():
        w_=re.sub(r'[\[\]]','',h['who']); w_=re.split(r'\s*;\s*',w_)[0].strip().replace('Merenptahs','Merenptah'); h['who']=w_
    k=known.key('mrj-rꜥw')
    if k in n: n[k]['sure']=False
    n[known.key('ḥrw-smꜣ-tꜣwj')]=dict(kind='god',who='Harsomtus, “Horus who unites the Two Lands”. Also the Horus name of King Mentuhotep II',sure=False)
    b['signs']={s_:k_ for s_,k_ in b['signs'].items() if len(s_.split())>=5}
    return b


# added by hand after build2() and clean_names(): God's Wives and Ahmose II, with their usual sign spellings
GW = [('jmn-jr-dj=s', "Amenirdis, God's Wife of Amun in the 25th Dynasty (two women had this name)"), ('šp-n-wpt', "Shepenupet, God's Wife of Amun (two women had this name)"), ('ꜥnḫ-n=s-nfr-jb-rꜥ', "Ankhnesneferibre, God's Wife of Amun in the 26th Dynasty")]
