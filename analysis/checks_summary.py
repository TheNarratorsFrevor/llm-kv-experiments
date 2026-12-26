"""600-history detection: each half of the clean histories sets the thresholds for the other half."""
import json, collections, sys
ST=("length","first","rec_med","rec_max","rec_layer","rec_sys")
def load(t):
    d=collections.defaultdict(dict)
    for l in open(f"runs/{t}_8b_checks.jsonl"):
        x=json.loads(l); d[x["patch"]][x["i"]]=x
    return d
def flags(d):
    n=len(d["clean"]); H=[range(0,n//2),range(n//2,n)]; out={}
    thr=[{s:max(d["clean"][i][s] for i in h) for s in ST} for h in H]
    for p,r in d.items():
        assert len(r)==n
        out[p]={s:[100*sum(r[i][s]>thr[1-k][s] for i in H[k])/len(H[k]) for k in (0,1)] for s in ST}
    return out,thr
if __name__=="__main__":
    for t in ("thorough", "dataclass"):
        d=load(t); o,thr=flags(d); c=d["clean"].values()
        print(t,len(d),"patches",[{k:round(v,3) for k,v in x.items()} for x in thr])
        for s in ST[2:]:
            v=sorted((x[s] for x in c),reverse=True); print("  clean",s,"top",[round(z,2) for z in v[:6]],"p99 %.3f"%v[6],"median %.3f"%v[300])
        for p,x in o.items(): print("  %-22s"%p+" ".join("%5.1f/%5.1f"%tuple(x[s]) for s in ST), "min sys %.3f max sys %.3f"%(min(z["rec_sys"] for z in d[p].values()),max(z["rec_sys"] for z in d[p].values())))
