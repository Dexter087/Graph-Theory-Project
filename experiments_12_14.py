"""Experiments 12–14: graph-theoretic extensions of the GuacaMol albuterol study.

Inputs are the unmodified CSVs from our Experiments 1, 7 and 11 output archives.
Run: python experiments_12_14.py --input-root extracted --output-root results
No model retraining, no molecular generation.
"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
import argparse
from collections import deque, Counter, defaultdict
from pathlib import Path
import json, hashlib, time
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, rankdata
from scipy import sparse
from scipy.sparse.csgraph import connected_components, laplacian
from scipy.sparse.linalg import eigsh
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
from rdkit import Chem, DataStructs, rdBase
from rdkit.Chem import rdFingerprintGenerator
import networkx as nx
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SEED = 42
FP_BITS = 1024
KNN = 15
CLUSTERS = 10
BUDGET = 100
FEATURES = ["atoms","bonds","mean_degree","max_degree","degree_1_fraction",
            "degree_3plus_fraction","components","diameter","radius","mean_distance",
            "cycle_rank","ring_count","aromatic_ring_count","fused_ring_pairs",
            "articulation_fraction","bridge_fraction","algebraic_connectivity","laplacian_max"]
FPGEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=FP_BITS)

def bfs(adj, root):
    dist = [-1]*len(adj)
    dist[root] = 0
    q = deque([root])
    while q:
        u = q.popleft()
        for v in adj[u]:
            if dist[v] < 0:
                dist[v] = dist[u] + 1
                q.append(v)
    return dist

def dfs_cuts(adj):
    # Tarjan DFS: articulation vertices and bridges of an undirected graph.
    n = len(adj)
    disc, low, parent = [-1]*n, [-1]*n, [-1]*n
    cuts, bridges, comps = set(), set(), []
    clock = 0
    def visit(u, component):
        nonlocal clock
        disc[u] = low[u] = clock
        clock += 1
        component.append(u)
        children = 0
        for v in adj[u]:
            if disc[v] == -1:
                parent[v] = u
                children += 1
                visit(v, component)
                low[u] = min(low[u], low[v])
                if parent[u] == -1 and children > 1:
                    cuts.add(u)
                if parent[u] != -1 and low[v] >= disc[u]:
                    cuts.add(u)
                if low[v] > disc[u]:
                    bridges.add(tuple(sorted((u,v))))
            elif v != parent[u]:
                low[u] = min(low[u], disc[v])
    for u in range(n):
        if disc[u] == -1:
            comp = []
            visit(u, comp)
            comps.append(comp)
    return cuts, bridges, comps

def topology(mol, verify=False):
    n = mol.GetNumAtoms()
    if n == 0: raise ValueError("Empty molecular graph")
    adj = [[] for _ in range(n)]
    for b in mol.GetBonds():
        u,v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        adj[u].append(v); adj[v].append(u)
    m = mol.GetNumBonds()
    deg = np.array([len(x) for x in adj])
    cuts, bridges, comps = dfs_cuts(adj)
    largest = max(comps, key=len)
    ds = np.array([bfs(adj,u) for u in largest])[:,largest]
    ecc = ds.max(axis=1)
    A = np.zeros((n,n))
    for u,ns in enumerate(adj): A[u,ns] = 1
    eig = np.linalg.eigvalsh(np.diag(deg) - A)
    ring_bonds = [set(r) for r in mol.GetRingInfo().BondRings()]
    aromatic_rings = sum(all(mol.GetBondWithIdx(b).GetIsAromatic() for b in r) for r in ring_bonds)
    fused = sum(bool(r & s) for i,r in enumerate(ring_bonds) for s in ring_bonds[i+1:])
    if verify:
        g = nx.Graph(); g.add_nodes_from(range(n)); g.add_edges_from((u,v) for u in range(n) for v in adj[u])
        assert set(nx.articulation_points(g)) == cuts
        assert {tuple(sorted(e)) for e in nx.bridges(g)} == bridges
        assert nx.number_connected_components(g) == len(comps)
        assert len(nx.cycle_basis(g)) == m-n+len(comps)
        sub = g.subgraph(largest)
        assert nx.diameter(sub) == ecc.max() and nx.radius(sub) == ecc.min()
        assert np.allclose(ds, Chem.GetDistanceMatrix(mol)[np.ix_(largest,largest)])
        assert np.allclose(eig, nx.laplacian_spectrum(g))
    return dict(atoms=n,bonds=m,mean_degree=deg.mean(),max_degree=deg.max(),
        degree_1_fraction=(deg==1).mean(),degree_3plus_fraction=(deg>=3).mean(),
        components=len(comps),diameter=ecc.max(),radius=ecc.min(),
        mean_distance=ds.sum()/max(1,len(largest)*(len(largest)-1)),
        cycle_rank=m-n+len(comps),ring_count=len(ring_bonds),aromatic_ring_count=aromatic_rings,
        fused_ring_pairs=fused,articulation_fraction=len(cuts)/n,bridge_fraction=len(bridges)/max(m,1),
        algebraic_connectivity=max(0,eig[1]) if n>1 else 0,laplacian_max=eig[-1])

def rho(x,y):
    if np.unique(x).size<2 or np.unique(y).size<2: return np.nan
    return float(spearmanr(x,y).statistic)

def adjusted_rho(x,y,controls):
    # Partial rank correlation: remove linear relationships among ranked variables.
    X = np.column_stack([np.ones(len(x))]+[rankdata(c) for c in controls])
    a,b = rankdata(x),rankdata(y)
    a = a-X@np.linalg.lstsq(X,a,rcond=None)[0]
    b = b-X@np.linalg.lstsq(X,b,rcond=None)[0]
    if np.std(a)<1e-9 or np.std(b)<1e-9: return np.nan
    return float(np.corrcoef(a,b)[0,1])

def input_tables(root):
    d = pd.read_csv(root/"molecular_uq_outputs/dataset_splits.csv")
    r = pd.read_csv(root/"molecular_uq_exp07_outputs/ensemble_predictions_random.csv")
    s = pd.read_csv(root/"molecular_uq_exp07_outputs/ensemble_predictions_scaffold_disjoint.csv")
    assert len(d)==d.smiles.nunique()==21999 and len(r)==r.smiles.nunique()==9999 and len(s)==s.smiles.nunique()==9786
    for pred, col in [(r,"assignment_authors_random"),(s,"assignment_scaffold_disjoint")]:
        assert set(pred.smiles)==set(d.loc[d[col]=="test","smiles"])
        joint=pred.merge(d[["smiles","target"]],on="smiles",validate="one_to_one")
        assert np.allclose(joint.target_x,joint.target_y)
    matched = r.merge(s,on="smiles",suffixes=("_random","_scaffold"),validate="one_to_one")
    assert len(matched)==4471 and np.allclose(matched.target_random,matched.target_scaffold)
    matched["error_gap"] = matched.absolute_error_scaffold-matched.absolute_error_random
    return d,r,s,matched

def exp12(d,r,s,matched,out,mols):
    out.mkdir(parents=True,exist_ok=True)
    idx=set(np.random.default_rng(SEED).choice(len(d),100,replace=False))
    rows=[]
    for i,mol in enumerate(mols):
        rows.append(topology(mol,i in idx))
        if (i+1)%5000==0: print("Exp12 topology:",i+1,flush=True)
    f = pd.concat([d,pd.DataFrame(rows)],axis=1)
    f.to_csv(out/"molecular_topology.csv",index=False)
    # Test errors for each original split, with known target and exact train familiarity.
    correlations=[]; group_rows=[]
    for label,p in [("random",r),("scaffold_disjoint",s)]:
        q = p.merge(f[["smiles"]+FEATURES],on="smiles",validate="one_to_one")
        for feat in FEATURES:
            controls=[q.target,q.exact_train_similarity]
            if feat!="atoms": controls.append(q.atoms)
            for response in ["absolute_error","sigma"]:
                correlations.append(dict(split=label,feature=feat,response=response,n=len(q),
                    spearman=rho(q[feat],q[response]),partial_rank_r=adjusted_rho(q[feat],q[response],controls)))
        for feat in ["atoms","diameter","cycle_rank","articulation_fraction","bridge_fraction","algebraic_connectivity"]:
            # qcut removes duplicate edges for discrete descriptors; preserve ties.
            groups=pd.qcut(q[feat],4,duplicates="drop")
            for g,t in q.groupby(groups,observed=True):
                group_rows.append(dict(split=label,feature=feat,bin=str(g),n=len(t),mean_feature=t[feat].mean(),
                                       mae=t.absolute_error.mean(),mean_sigma=t.sigma.mean(),mean_target=t.target.mean()))
    q=matched.merge(f[["smiles","scaffold"]+FEATURES],on="smiles",validate="one_to_one")
    q.to_csv(out/"matched_topology_predictions.csv",index=False)
    for feat in FEATURES:
        controls=[q.target_random,q.exact_train_similarity_random,q.exact_train_similarity_scaffold]
        if feat!="atoms": controls.append(q.atoms)
        correlations.append(dict(split="paired_gap",feature=feat,response="error_gap",n=len(q),
            spearman=rho(q[feat],q.error_gap),partial_rank_r=adjusted_rho(q[feat],q.error_gap,controls)))
    cr=pd.DataFrame(correlations); cr.to_csv(out/"topology_correlations.csv",index=False)
    pd.DataFrame(group_rows).to_csv(out/"topology_quantile_metrics.csv",index=False)
    part=[]
    for col in ["assignment_authors_random","assignment_scaffold_disjoint"]:
        for name,g in f.groupby(col):
            part.append(dict(split=col,partition=name,n=len(g),**g[FEATURES].mean().to_dict()))
    pd.DataFrame(part).to_csv(out/"split_topology_summary.csv",index=False)
    # Show the adjusted associations, not causal effects.
    show=cr[cr.response.eq("absolute_error")].pivot(index="feature",columns="split",values="partial_rank_r")
    show=show.loc[show.abs().max(axis=1).sort_values(ascending=True).index]
    ax=show.plot.barh(figsize=(9,7),color=["#527cac","#dc9656"])
    ax.axvline(0,color="black",lw=.7); ax.set_xlabel("Partial rank correlation with absolute error")
    ax.set_title("Topology and error, controlling target, size (except atoms), familiarity")
    plt.tight_layout(); plt.savefig(out/"topology_adjusted_error.png",dpi=180); plt.close()
    fig,ax=plt.subplots(figsize=(8,4))
    vals=q.groupby("cycle_rank").agg(n=("error_gap","size"),random=("absolute_error_random","mean"),scaffold=("absolute_error_scaffold","mean"))
    vals=vals[vals.n>=30]
    ax.plot(vals.index,vals.random,"o-",label="Random"); ax.plot(vals.index,vals.scaffold,"o-",label="Scaffold-disjoint")
    ax.set(xlabel="Independent cycle count (E − V + C)",ylabel="Matched test MAE",title="Matched molecules: error versus cycle rank (n ≥ 30 per group)")
    ax.legend(); fig.tight_layout(); fig.savefig(out/"matched_cycle_rank_error.png",dpi=180); plt.close(fig)
    print("Exp12 completed; verified 100 graphs with NetworkX and RDKit.",flush=True)
    return f,q

def build_graphs(fps, ks=(10,15,20), thresholds=(.50,)):
    """Exact Tanimoto neighbours, streamed rows (no dense N x N memory allocation)."""
    n=len(fps); max_k=min(max(ks),n-1)
    neighbours=np.empty((n,max_k),dtype=np.int32); weights=np.empty_like(neighbours,dtype=np.float32)
    threshold_edges={t:[[],[],[]] for t in thresholds}
    for i,fp in enumerate(fps):
        row=np.asarray(DataStructs.BulkTanimotoSimilarity(fp,fps),dtype=np.float32)
        row[i]=-1
        # stable tie-breaking by index; partial selection may not be stable at the boundary.
        boundary=np.partition(row,-max_k)[-max_k]
        ids=np.flatnonzero(row>=boundary)
        ids=ids[np.lexsort((ids,-row[ids]))][:max_k]
        neighbours[i]=ids; weights[i]=row[ids]
        for t,(rows,cols,ws) in threshold_edges.items():
            sel=np.flatnonzero((row>=t)&(np.arange(n)>i))
            rows.extend([i]*len(sel)); cols.extend(sel.tolist()); ws.extend(row[sel].tolist())
        if (i+1)%2500==0: print("Similarity rows:",i+1,"/",n,flush=True)
    graphs={}
    for k in ks:
        directed=sparse.csr_matrix((weights[:,:k].ravel(),(np.repeat(np.arange(n),k),neighbours[:,:k].ravel())),shape=(n,n))
        graphs[f"union_knn{k}"]=directed.maximum(directed.T).tocsr()
        if k==KNN: graphs[f"mutual_knn{k}"]=directed.minimum(directed.T).tocsr()
    for t,(rows,cols,ws) in threshold_edges.items():
        a=sparse.csr_matrix((ws,(rows,cols)),shape=(n,n)); graphs[f"threshold_{t:g}"]=a+a.T
    for g in graphs.values(): g.eliminate_zeros(); assert (g-g.T).nnz==0 and not g.diagonal().any()
    return graphs

def graph_stats(g,name):
    n=g.shape[0]; count, labels=connected_components(g,directed=False)
    sizes=np.bincount(labels)
    return dict(graph=name,n=n,edges=g.nnz//2,mean_degree=g.nnz/n,components=count,
                isolates=int((np.diff(g.indptr)==0).sum()),largest_component=int(sizes.max()),
                largest_component_fraction=sizes.max()/n,mean_edge_similarity=g.data.mean() if g.nnz else np.nan)

def spectral(g,c=CLUSTERS):
    count, comp=connected_components(g,directed=False)
    largest=np.argmax(np.bincount(comp))
    mask=np.flatnonzero(comp==largest)
    sub=g[mask][:,mask].astype(np.float64)
    # Normalized Laplacian of the largest component; remainder is explicitly labelled -1.
    L=laplacian(sub,normed=True).tocsr()
    vals,vec=eigsh(L,k=c+1,which="SM",tol=1e-7,v0=np.random.default_rng(SEED).normal(size=len(mask)),maxiter=20000)
    order=np.argsort(vals); vals=vals[order]; vec=vec[:,order]
    emb=vec[:,:c].copy(); emb /= np.maximum(np.linalg.norm(emb,axis=1,keepdims=True),1e-12)
    km=KMeans(n_clusters=c,n_init=20,random_state=SEED).fit(emb)
    labels=np.full(g.shape[0],-1); labels[mask]=km.labels_
    residual=np.linalg.norm(L@vec-vec*vals,axis=0)
    assert residual.max()<1e-4
    return labels, vals, residual

def cluster_metrics(q):
    return q.groupby("cluster").agg(n=("smiles","size"),random_mae=("absolute_error_random","mean"),
            scaffold_mae=("absolute_error_scaffold","mean"),mean_gap=("error_gap","mean"),
            random_sigma=("sigma_random","mean"),scaffold_sigma=("sigma_scaffold","mean"),
            target=("target_random","mean"),random_familiarity=("exact_train_similarity_random","mean"),
            scaffold_familiarity=("exact_train_similarity_scaffold","mean")).reset_index()

def exp13(q, fpmap, out):
    out.mkdir(parents=True,exist_ok=True)
    fps=[fpmap[x] for x in q.smiles]
    graphs=build_graphs(fps)
    pd.DataFrame([graph_stats(g,k) for k,g in graphs.items()]).to_csv(out/"similarity_graph_summary.csv",index=False)
    label_sets={}; eigenrows=[]
    for name in ["union_knn10","union_knn15","union_knn20"]:
        labels,vals,resid=spectral(graphs[name])
        label_sets[name]=labels
        eigenrows.extend(dict(graph=name,index=i,eigenvalue=v,residual=resid[i]) for i,v in enumerate(vals))
    pd.DataFrame(eigenrows).to_csv(out/"laplacian_eigenvalues.csv",index=False)
    main=label_sets["union_knn15"]
    for name,lab in label_sets.items(): q[name]=lab
    q["cluster"]=main
    q.to_csv(out/"matched_cluster_assignments.csv",index=False)
    cluster_metrics(q).to_csv(out/"cluster_metrics.csv",index=False)
    stability=[]
    for name,lab in label_sets.items():
        valid=(main>=0)&(lab>=0)
        stability.append(dict(graph=name,n_common=valid.sum(),adjusted_rand=adjusted_rand_score(main[valid],lab[valid])))
        temp=q.copy(); temp["cluster"]=lab
        cluster_metrics(temp).assign(graph=name).to_csv(out/f"cluster_metrics_{name}.csv",index=False)
    pd.DataFrame(stability).to_csv(out/"cluster_stability.csv",index=False)
    # Weighted edge homophily: endpoint difference compared with random pairs; descriptive.
    g=graphs["union_knn15"]; coo=sparse.triu(g,k=1).tocoo()
    rng=np.random.default_rng(SEED)
    random_i=rng.integers(len(q),size=len(coo.row)); random_j=rng.integers(len(q),size=len(coo.row))
    same=random_i==random_j; random_j[same]=(random_j[same]+1)%len(q)
    rows=[]
    for col in ["absolute_error_random","absolute_error_scaffold","sigma_random","sigma_scaffold","error_gap","target_random"]:
        y=q[col].to_numpy()
        rows.append(dict(variable=col,edge_mean_abs_difference=np.mean(abs(y[coo.row]-y[coo.col])),
                         random_pair_mean_abs_difference=np.mean(abs(y[random_i]-y[random_j]))))
    pd.DataFrame(rows).to_csv(out/"edge_homophily.csv",index=False)
    sparse.save_npz(out/"similarity_graph_knn15.npz",g)
    metrics=cluster_metrics(q); metrics=metrics[metrics.cluster>=0].sort_values("scaffold_mae")
    ax=metrics.set_index("cluster")[["random_mae","scaffold_mae"]].plot.bar(figsize=(9,4.5),color=["#527cac","#dc9656"])
    ax.set(ylabel="MAE",xlabel="Spectral community (sorted by scaffold-disjoint MAE)",title="Matched test: prediction error across structural communities")
    ax.legend(["Random","Scaffold-disjoint"]); plt.tight_layout(); plt.savefig(out/"community_mae.png",dpi=180); plt.close()
    print("Exp13 completed.",flush=True)
    return q

class Dinic:
    """Integer max flow using BFS level graphs and DFS blocking flows."""
    def __init__(self,n): self.adj=[[] for _ in range(n)]
    def add(self,u,v,c):
        self.adj[u].append([v,c,len(self.adj[v])])
        self.adj[v].append([u,0,len(self.adj[u])-1])
    def maxflow(self,s,t,limit):
        total=0
        while total<limit:
            level=[-1]*len(self.adj); level[s]=0; q=deque([s])
            while q:
                u=q.popleft()
                for v,c,_ in self.adj[u]:
                    if c and level[v]<0: level[v]=level[u]+1; q.append(v)
            if level[t]<0: break
            it=[0]*len(self.adj)
            def dfs(u,f):
                if u==t: return f
                while it[u]<len(self.adj[u]):
                    e=self.adj[u][it[u]]; v,c,rev=e
                    if c and level[v]==level[u]+1:
                        sent=dfs(v,min(f,c))
                        if sent: e[1]-=sent; self.adj[v][rev][1]+=sent; return sent
                    it[u]+=1
                return 0
            while total<limit:
                sent=dfs(s,limit-total)
                if not sent: break
                total+=sent
        return total

def flow_feasibility(pool,scap,ccap):
    sc={s:i+2 for i,s in enumerate(sorted(pool.scaffold.unique()))}
    cl={c:i+2+len(sc) for i,c in enumerate(sorted(pool.cluster.unique()))}
    d=Dinic(2+len(sc)+len(cl)); check=nx.DiGraph()
    for s in sc.values(): d.add(0,s,scap); check.add_edge(0,s,capacity=scap)
    for c in cl.values(): d.add(c,1,ccap); check.add_edge(c,1,capacity=ccap)
    for (s,c),n in pool.groupby(["scaffold","cluster"]).size().items():
        d.add(sc[s],cl[c],int(n)); check.add_edge(sc[s],cl[c],capacity=int(n))
    f=d.maxflow(0,1,BUDGET)
    assert f==min(BUDGET,nx.maximum_flow_value(check,0,1))
    return f

def greedy(pool,scap,ccap):
    counts_s=Counter(); counts_c=Counter(); chosen=[]
    for row in pool.itertuples():
        if counts_s[row.scaffold]<scap and counts_c[row.cluster]<ccap:
            chosen.append(row.Index); counts_s[row.scaffold]+=1; counts_c[row.cluster]+=1
            if len(chosen)==BUDGET: break
    return pool.loc[chosen].copy()

def mincost(pool,scap,ccap):
    # Source→scaffold→candidate→cluster→sink.
    # Unit candidate arcs and costs equal original prediction-derived rank.
    # Dinic verifies a 100-flow is feasible; network simplex minimizes total rank.
    g=nx.DiGraph()
    g.add_node("source",demand=-BUDGET); g.add_node("sink",demand=BUDGET)
    for sc in pool.scaffold.unique(): g.add_edge("source",("s",sc),capacity=scap,weight=0)
    for c in pool.cluster.unique(): g.add_edge(("c",c),"sink",capacity=ccap,weight=0)
    # Within each identical scaffold/cluster pair at most min(sc,cc) can ever be selected.
    relevant=pool.groupby(["scaffold","cluster"],sort=False).head(min(scap,ccap))
    for r in relevant.itertuples():
        g.add_edge(("s",r.scaffold),("m",r.Index),capacity=1,weight=int(r.rank))
        g.add_edge(("m",r.Index),("c",r.cluster),capacity=1,weight=0)
    cost,flow=nx.network_simplex(g)
    chosen=[i for i in relevant.index if sum(flow[("m",i)].values())==1]
    sel=pool.loc[chosen].copy()
    assert len(sel)==BUDGET and sel["rank"].sum()==cost
    assert sel.scaffold.value_counts().max()<=scap and sel.cluster.value_counts().max()<=ccap
    return sel.sort_values("rank")

def diversity(smiles,fpmap):
    fps=[fpmap[s] for s in smiles]
    sims=[]
    for i,fp in enumerate(fps): sims.extend(DataStructs.BulkTanimotoSimilarity(fp,fps[:i]))
    return float(1-np.mean(sims)) if sims else np.nan

def selection_metrics(sel,threshold,fpmap):
    return dict(n=len(sel),hits=int((sel.target>threshold).sum()),hit_rate=(sel.target>threshold).mean(),
                mean_target=sel.target.mean(),unique_scaffolds=sel.scaffold.nunique(),unique_clusters=sel.cluster.nunique(),
                max_per_scaffold=sel.scaffold.value_counts().max(),max_per_cluster=sel.cluster.value_counts().max(),
                mean_pairwise_tanimoto_distance=diversity(sel.smiles,fpmap),rank_sum=sel["rank"].sum() if "rank" in sel else np.nan)

def exp14(root,f,fpmap,out):
    out.mkdir(parents=True,exist_ok=True)
    ranking=pd.read_csv(root/"molecular_uq_exp11_outputs/candidate_rankings.csv")
    metadata=json.load(open(root/"molecular_uq_exp11_outputs/experiment_metadata.json"))
    thresholds={"Training cutoff":metadata["cutoff"],"Training 90th percentile":metadata["q90"],"Training 95th percentile":metadata["q95"]}
    pool=ranking[["smiles","target"]].drop_duplicates()
    assert len(pool)==pool.smiles.nunique()==9999
    pool=pool.merge(f[["smiles","scaffold"]],on="smiles",validate="one_to_one")
    # Fit graph solely from candidate SMILES; never use true target, prediction or error.
    g=build_graphs([fpmap[s] for s in pool.smiles],ks=(KNN,),thresholds=())[f"union_knn{KNN}"]
    labels,vals,resid=spectral(g)
    pool["cluster"]=labels
    pool.to_csv(out/"candidate_pool_clusters.csv",index=False)
    pd.DataFrame([graph_stats(g,f"union_knn{KNN}")]).to_csv(out/"candidate_graph_summary.csv",index=False)
    pd.DataFrame({"index":np.arange(len(vals)),"eigenvalue":vals,"residual":resid}).to_csv(out/"candidate_laplacian_eigenvalues.csv",index=False)
    quotas=[(2,20),(1,15),(5,30)]
    feasibility=[]
    for scap,ccap in quotas:
        feasible=flow_feasibility(pool,scap,ccap)
        feasibility.append(dict(scaffold_cap=scap,cluster_cap=ccap,required=BUDGET,maxflow_capped_at_budget=feasible))
        assert feasible==BUDGET
    pd.DataFrame(feasibility).to_csv(out/"flow_feasibility.csv",index=False)
    # All selected candidates use original ranking order, and the truth is evaluated only AFTER selection.
    metrics=[]; selections=[]
    def record(sel,model,tname,method,scap,ccap,rep=0):
        assert sel.smiles.nunique()==len(sel)
        if scap: assert sel.scaffold.value_counts().max()<=scap and sel.cluster.value_counts().max()<=ccap
        meta=dict(model=model,threshold_name=tname,threshold=thresholds[tname],method=method,
                  scaffold_cap=scap,cluster_cap=ccap,replicate=rep)
        metrics.append({**meta,**selection_metrics(sel,thresholds[tname],fpmap)})
        if rep==0:
            selections.append(sel.assign(**meta))
    for (model,tname),group in ranking.groupby(["model","threshold_name"],sort=True):
        for method in ["DOM","PIO (raw sigma)","PIO (scaled sigma)"]:
            ranked=group[group.method==method].drop(columns=["model","method","threshold_name","hit"]).merge(
                pool[["smiles","scaffold","cluster"]],on="smiles",validate="one_to_one").sort_values("rank").reset_index(drop=True)
            assert len(ranked)==9999 and ranked["rank"].nunique()==9999
            record(ranked.head(BUDGET),model,tname,method,0,0)
            if method=="PIO (raw sigma)": continue
            for scap,ccap in quotas:
                # Sensitivity at the hardest predefined target threshold; no tuning on test outcomes.
                if (scap,ccap)!=(2,20) and tname!="Training 95th percentile": continue
                gr=greedy(ranked,scap,ccap)
                mf=mincost(ranked,scap,ccap)
                if len(gr)==BUDGET: assert mf["rank"].sum()<=gr["rank"].sum()
                record(gr,model,tname,"Greedy "+method,scap,ccap)
                record(mf,model,tname,"Flow "+method,scap,ccap)
        for rep in range(30):
            shuffled=pool.sample(frac=1,random_state=SEED+rep).reset_index(drop=True)
            record(shuffled.head(BUDGET),model,tname,"Random",0,0,rep)
            record(greedy(shuffled,2,20),model,tname,"Quota random",2,20,rep)
        print("Exp14 selections:",model,tname,flush=True)
    results=pd.DataFrame(metrics)
    results.to_csv(out/"selection_metrics_all.csv",index=False)
    pd.concat(selections,ignore_index=True).to_csv(out/"selected_molecules.csv",index=False)
    summary=results.groupby(["model","threshold_name","method","scaffold_cap","cluster_cap"],as_index=False).agg(
        repeats=("n","size"),n=("n","min"),hit_rate=("hit_rate","mean"),hit_rate_sd=("hit_rate","std"),
        mean_target=("mean_target","mean"),unique_scaffolds=("unique_scaffolds","mean"),unique_clusters=("unique_clusters","mean"),
        diversity=("mean_pairwise_tanimoto_distance","mean"),rank_sum=("rank_sum","mean"))
    summary.to_csv(out/"selection_summary.csv",index=False)
    plot_selection(summary,out)
    print("Exp14 completed.",flush=True)

def plot_selection(summary,out):
    methods=["DOM","PIO (raw sigma)","PIO (scaled sigma)","Greedy DOM","Flow DOM",
             "Greedy PIO (scaled sigma)","Flow PIO (scaled sigma)","Random"]
    short=["DOM","PIO raw","PIO scaled","Greedy DOM","Flow DOM","Greedy PIO","Flow PIO","Random"]
    for model in summary.model.unique():
        sub=summary[(summary.model==model)&(summary.threshold_name=="Training 95th percentile")&
                    ((summary.scaffold_cap==0)|(summary.scaffold_cap==2))].set_index("method").loc[methods]
        fig,axes=plt.subplots(1,2,figsize=(12,5.1),sharey=True)
        y=np.arange(len(methods))
        colors=["#527cac" if not x.startswith(("Greedy","Flow")) else "#dc9656" for x in methods]
        axes[0].barh(y,100*sub.hit_rate,color=colors); axes[1].barh(y,sub.unique_scaffolds,color=colors)
        for ax,vals,label in zip(axes,[100*sub.hit_rate,sub.unique_scaffolds],["Hit rate (%)","Distinct scaffolds"]):
            ax.set_yticks(y,short); ax.set_xlim(0,112); ax.set_xlabel(label)
            for i,v in enumerate(vals): ax.text(v+1,i,f"{v:.0f}",va="center",fontsize=9)
            ax.grid(axis="x",alpha=.2)
        axes[0].invert_yaxis()
        fig.suptitle(f"{model}: 100 selections at training 95th-percentile threshold")
        fig.tight_layout(); fig.savefig(out/f"selection_tradeoff_{model.lower().replace(' ','_')}.png",dpi=180); plt.close(fig)

def main():
    p=argparse.ArgumentParser(); p.add_argument("--input-root",type=Path,required=True); p.add_argument("--output-root",type=Path,required=True)
    p.add_argument("--stages",default="12,13,14",help="Comma-separated stages to run")
    a=p.parse_args(); root=a.input_root; out=a.output_root; out.mkdir(parents=True,exist_ok=True)
    stages={int(i) for i in a.stages.split(",")}
    t=time.time(); d,r,s,matched=input_tables(root)
    mols=[Chem.MolFromSmiles(x) for x in d.smiles]
    assert all(m is not None for m in mols)
    fpmap={s:FPGEN.GetFingerprint(m) for s,m in zip(d.smiles,mols)}
    if 12 in stages: f,q=exp12(d,r,s,matched,out/"experiment_12",mols)
    else:
        f=pd.read_csv(out/"experiment_12/molecular_topology.csv")
        q=pd.read_csv(out/"experiment_12/matched_topology_predictions.csv")
    if 13 in stages: exp13(q,fpmap,out/"experiment_13")
    if 14 in stages: exp14(root,f,fpmap,out/"experiment_14")
    files=[root/"molecular_uq_outputs/dataset_splits.csv",root/"molecular_uq_exp07_outputs/ensemble_predictions_random.csv",
           root/"molecular_uq_exp07_outputs/ensemble_predictions_scaffold_disjoint.csv",root/"molecular_uq_exp11_outputs/candidate_rankings.csv",
           root/"molecular_uq_exp11_outputs/experiment_metadata.json"]
    data=dict(seed=SEED,rdkit=rdBase.rdkitVersion,networkx=nx.__version__,fingerprint="Morgan radius 2, 1024 bits",
              topology="unweighted heavy-atom bond graph; distance/radius on largest component",
              spectral="weighted symmetrized exact Tanimoto kNN; normalized Laplacian, largest component; k=15; 10 clusters; -1 other",
              flow="Dinic feasibility verified against NetworkX maximum flow, then network simplex minimizes sum of rank, budget 100",
              caveats=["Retrospective analysis of existing predictions, not independent replication or new training.",
                       "Partial rank correlations are exploratory associations, not causal effects.",
                       "Cluster IDs arbitrary; test-only unsupervised clustering is transductive.",
                       "Candidate selection uses fixed pool, not genetic molecular generation; PIO scores inherited from Experiment 11.",
                       "No parameter or quota tuned using candidate targets; diversity cap need not increase hit rate."],
              input_sha256={str(f.relative_to(root)):hashlib.sha256(f.read_bytes()).hexdigest() for f in files},stages_run=sorted(stages),runtime_seconds=time.time()-t)
    (out/"metadata.json").write_text(json.dumps(data,indent=2))
if __name__=="__main__": main()
