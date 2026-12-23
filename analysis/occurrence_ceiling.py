"""How far can the occurrence of values in the complete rows raise the ceiling of the sum (thesis, Appendix G.1)?

The value-axis model scores a candidate by its offset from the question row and by how often the candidate occurs in the
complete rows. For every difference b - a this searches greedily for a ranking of (offset, occurs) pairs, on simulated
complete rows, and scores it on fresh ones. A search, so a lower bound on what this information allows.
    python3 analysis/occurrence_ceiling.py
"""
import numpy as np, collections
rng=np.random.default_rng(0)
P=np.array([(a,b) for a in range(1,50) for b in range(1,51-a)]); assert len(P)==1225
N=20000
def occ(n):
    r=P[rng.integers(len(P),size=(n,2))]; O=np.zeros((n,151),bool); i=np.arange(n)
    for j in (0,1):
        a,b=r[:,j,0],r[:,j,1]
        for v in (a,b,a+b): O[i,v]=True
    return O
O=occ(N); T=occ(N); base=tot=totT=0
for d in range(-48,49):
    A=np.array([a for a,b in P if b-a==d]); n=len(A); base+=1
    # candidate offset index k <-> the answer if a were A[k]: value at true a: a + d + A[k]
    def run(M,order,dflt):
        s=0
        for ai,a in enumerate(A):
            ans=np.full(len(M),dflt)
            for k in reversed(order): ans[M[:,a+d+A[k]]]=k
            s+=(ans==ai).mean()
        return s
    best=None
    for dflt in {0,n//2,n-1}:
        order=[]; cur=run(O[:3000],order,dflt)
        gains=[]
        for k in range(n):
            if k==dflt: continue
            g=O[:,2*A[k]+d].mean()-O[:,A[dflt]+d+A[k]].mean()
            if g>0: gains.append((g,k))
        for g,k in sorted(gains,reverse=True)[:12]:
            c=run(O[:3000],order+[k],dflt)
            if c>cur+1e-3: order.append(k); cur=c
        if best is None or cur>best[0]: best=(cur,order,dflt)
    totT+=run(T,best[1],best[2])
print("without occurrences %.2f%%  with occurrences, fresh sample %.2f%%"%(100*base/1225,100*totT/1225))
