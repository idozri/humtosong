import json, numpy as np
from humtosong import match, contour, pitch
from humtosong.dtw import dtw_to_all
from humtosong.paths import DATA
rows=json.load(open(DATA/"results/VALID_tiny_baseline.json"))
songs,flat,off,conts=match.load_references(); idx={s:i for i,s in enumerate(songs)}
fails=[r for r in rows if r["ranking"][0]!=r["truth"]]
def rank(q,t,scales,shifts):
    c=np.min([dtw_to_all(q*s+h,flat,off) for s in scales for h in shifts],axis=0)
    return int((c<c[t]).sum())+1
cfg={"scale only (0.6-1.1)":([.6,.7,.8,.9,1.0,1.1],[0]),"shift only (-4..4)":([1.0],range(-4,5)),"scale+shift":([.6,.7,.8,.9,1.0,1.1],range(-4,5))}
for name,(sc,sh) in cfg.items():
    R=[];
    for r in fails:
        q=contour.query_contour(*pitch.load_pitch(r["stem"],"tiny")).astype(float)
        R.append(rank(q,idx[r["truth"]],sc,list(sh)))
    R=np.array(R); m3=np.array([r["stem"].startswith(("M03","M02")) for r in fails])
    print(f"{name:22s} rank1 {int((R==1).sum())}/{len(R)} (M02+M03: {int((R[m3]==1).sum())}/{m3.sum()}), top5 {int((R<=5).sum())}, median rank {np.median(R):.0f}")
