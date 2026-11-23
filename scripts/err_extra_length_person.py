import json, numpy as np
from collections import defaultdict
from humtosong import match, contour, pitch
from humtosong.dtw import dtw_cost
from humtosong.paths import DATA
from humtosong.reference import parse_id
rows=json.load(open(DATA/"results/VALID_tiny_baseline.json"))
songs,flat,off,conts=match.load_references(); idx={s:i for i,s in enumerate(songs)}
L=lambda s: len(conts[idx[s]])
fa=[r for r in rows if r["ranking"][0]!=r["truth"]]
ok=[r for r in rows if r["ranking"][0]==r["truth"]]
qlen={}
for r in rows:
    f0,per=pitch.load_pitch(r["stem"],"tiny"); qlen[r["stem"]]=len(contour.query_contour(f0,per)); r["f0"]=f0; r["per"]=per
rat=np.array([qlen[r["stem"]]/L(r["ranking"][0]) for r in fa])
print("failures: q_len / wrong-top1 ref len: <0.8:",(rat<0.8).sum()," 0.8-1.25:",((rat>=.8)&(rat<=1.25)).sum()," >1.25:",(rat>1.25).sum(), "of",len(fa))
rt=np.array([qlen[r["stem"]]/L(r["truth"]) for r in rows])
print("ALL queries q_len/truth_len: min %.2f p1 %.2f p99 %.2f max %.2f"%(rt.min(),*np.percentile(rt,[1,99]),rt.max()))
# sibling analysis
sib=[r for r in fa if r["ranking"][0].split("_")[0]==r["truth"].split("_")[0]]
print("sibling errors by truth song:",{k:sum(r['truth']==k for r in sib) for k in set(r['truth'] for r in sib)})
pairs=defaultdict(list)
for s in songs: pairs[s.split("_")[0]].append(s)
d=[]
for m,ss in pairs.items():
    if len(ss)==2:
        a,b=[conts[idx[x]].astype(float) for x in ss]; d.append((dtw_cost(a,b),m))
d.sort(); print("sibling-ref DTW cost (semitones/frame) lowest 5:",[(round(c,2),m) for c,m in d[:5]],"median",round(np.median([c for c,_ in d]),2))
print("for contrast, median cost query-vs-truth over VALID:",round(np.median([r['truth_cost'] for r in rows]),2))
# person stats
g=defaultdict(list)
for r in rows:
    v=(r["per"]>.5)&(r["f0"]>0); g[parse_id(r["stem"]).person].append((np.median(69+12*np.log2(r["f0"][v]/440)), r["per"][v].mean(), v.mean(), r["ranking"][0]!=r["truth"], r["truth_cost"]))
print("person  median MIDI  mean per  voiced%  fail  median truth_cost")
for p,v in sorted(g.items()):
    a=np.array(v,float); print(p, round(np.median(a[:,0]),1), round(a[:,1].mean(),2), round(a[:,2].mean(),2), round(a[:,3].mean(),2), round(np.median(a[:,4]),2))
