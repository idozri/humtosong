import json, numpy as np
from humtosong import match, contour, pitch
from humtosong.dtw import dtw_to_all, dtw_cost
from humtosong.paths import DATA
rows=json.load(open(DATA/"results/VALID_tiny_baseline.json"))
songs,flat,off,conts=match.load_references(); idx={s:i for i,s in enumerate(songs)}
pairs={}
for s in songs: pairs.setdefault(s.split("_")[0],[]).append(s)
z=[m for m,ss in pairs.items() if len(ss)==2 and dtw_cost(*[conts[idx[x]].astype(float) for x in ss])<1e-6]
valid_music={r["truth"].split("_")[0] for r in rows}
print("identical sibling pairs in the 1000-song set:",len(z),"of",sum(len(v)==2 for v in pairs.values()),"; VALID music IDs among them:",sorted(set(z)&valid_music))
print("VALID queries whose song has an identical sibling:",sum(r["truth"].split("_")[0] in z for r in rows))
m3=[r for r in rows if r["stem"].startswith("M03") and r["ranking"][0]!=r["truth"]][:12]
res=[]
for r in m3:
    pitch.extract_cached(r["stem"],"full")
    q=contour.query_contour(*pitch.load_pitch(r["stem"],"full")).astype(float)
    c=dtw_to_all(q,flat,off); t=idx[r["truth"]]
    res.append((r["ranking"].index(r["truth"])+1,int((c<c[t]).sum())+1))
print("M03 failures, truth rank tiny->full:",res)
print("rank-1 under full: %d/%d ; improved %d, worse %d"%(sum(b==1 for a,b in res),len(res),sum(b<a for a,b in res),sum(b>a for a,b in res)))
