"""Can a rule of I-RAVEN-Weave be moved to another line direction? The cells of the lines along d take the places of the lines
along e, and the solver of the dataset is asked for the answer (99 to 100% in the four rule types that act along lines).
    srun -p amdfast --cpus-per-task=32 python3 analysis/iq_v2_line_symmetry.py
"""
import sys,json,collections,multiprocessing; sys.path[:0]=["data_prep","analysis"]
import numpy as np, generate_iraven_iq_v2_1 as G
L=G.LINES_1D; print({d:L[d] for d in G.DIR_1D_SUBS})
def one(a):
    reg,cfg,d,grid=a; out={}
    for e in G.DIR_1D_SUBS:                       # the cells of the lines along d take the places of the lines along e
        g=[None]*9
        for i in range(3):
            for j in range(3): g[L[e][i][j]]=grid[L[d][i][j]]
        out[e]=G.completions(g[:8],cfg)=={g[8]}
    return reg,d,out
if __name__=="__main__":
    z=np.load("experiments/baselines/data/iraven_iq_v2_1.npz"); m=json.loads(str(z["meta"])); R,C,Q=m["regimes"],m["constellations"],m["dir_subs"]
    tr=z["train_regime"]; ds=z["train_dir_sub"]; print("training puzzles by line direction",{R[r][:12]:{Q[d]:int(((tr==r)&(ds==d)).sum()) for d in np.unique(ds[tr==r])} for r in (0,4,5,6)})
    rng=np.random.RandomState(1); jobs=[]
    for r in (0,4,5,6):
        for i in rng.permutation(np.flatnonzero(z["unseen_regime"]==r))[:250]:
            d=Q[z["unseen_dir_sub"][i]]
            if d not in G.DIR_1D_SUBS: continue
            p=[tuple(tuple(int(x) for x in o) for o in q if o[0]>=0) for q in z["unseen_vals"][i]]
            jobs.append((R[r],C[z["unseen_cfg"][i]],d,p[:8]+[p[8+int(z["unseen_y"][i])]]))
    hit=collections.Counter(); n=collections.Counter()
    with multiprocessing.Pool(32) as pool:
        for reg,d,out in pool.imap_unordered(one,jobs,chunksize=8):
            for e,ok in out.items(): hit[reg]+=ok; n[reg]+=1
    print("still solved after moving the rule to any other direction",{k[:14]:round(100*hit[k]/n[k],1) for k in n},"puzzles",len(jobs))
