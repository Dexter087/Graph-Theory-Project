from pathlib import Path
import zipfile, io, numpy as np, pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from scipy.stats import spearmanr
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parent.parent
OUT=Path(__file__).resolve().parent
RDLogger.DisableLog('rdApp.*')
splits=['authors_random','scaffold_disjoint']
with zipfile.ZipFile(ROOT/'molecular_uq_outputs(1).zip') as z:
    data=pd.read_csv(z.open('dataset_splits.csv'),keep_default_na=False)
    rf={s:pd.read_csv(z.open(f'predictions_{s}.csv')) for s in splits}
with zipfile.ZipFile(ROOT/'zip.zip') as z:
    with zipfile.ZipFile(io.BytesIO(z.read('zip/molecular_uq_exp02_outputs.zip'))) as d:
        gnn={s:pd.read_csv(d.open(f'evaluation_predictions_{s}.csv')) for s in splits}
assert data.smiles.is_unique
gen=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=1024)
fps=[gen.GetFingerprint(Chem.MolFromSmiles(smi)) for smi in data.smiles]
print('Fingerprints:',len(fps),flush=True)
overlap=[]; audit=[]; novelty=[]; correlations=[]; results={}
for s in splits:
    col='assignment_'+s
    train=data[data[col]=='train']; val=data[data[col].isin(['val','validation'])]; test=data[data[col]=='test']
    assert len(train)+len(val)+len(test)==len(data)
    for a,b,an,bn in [(train,val,'train','validation'),(train,test,'train','test'),(val,test,'validation','test')]:
        shared=set(a.scaffold)&set(b.scaffold)
        overlap.append(dict(split=s,partition_a=an,partition_b=bn,shared_scaffolds=len(shared),shared_smiles=len(set(a.smiles)&set(b.smiles)),b_molecules_with_shared_scaffold=int(b.scaffold.isin(shared).sum()),b_n=len(b)))
    pred=test[['smiles','scaffold','target']].merge(rf[s][['smiles','true_value','prediction','approx_train_similarity','uncertainty_proxy']].rename(columns={'prediction':'rf_prediction','true_value':'rf_true'}),on='smiles',validate='one_to_one').merge(gnn[s][['smiles','true_value','prediction']].rename(columns={'prediction':'dmpnn_prediction','true_value':'gnn_true'}),on='smiles',validate='one_to_one')
    assert len(pred)==len(test) and np.allclose(pred.target,pred.rf_true) and np.allclose(pred.target,pred.gnn_true) and pred.smiles.tolist()==test.smiles.tolist()
    pred['shared_scaffold']=pred.scaffold.isin(set(train.scaffold))
    train_fps=[fps[i] for i in train.index]
    pred['exact_train_similarity']=[max(DataStructs.BulkTanimotoSimilarity(fps[i],train_fps)) for i in test.index]
    for model in ['rf','dmpnn']:
        pred[model+'_absolute_error']=abs(pred[model+'_prediction']-pred.target)
        for group,sub in pred.groupby('shared_scaffold'):
            audit.append(dict(split=s,shared_scaffold=group,model=model,n=len(sub),mae=sub[model+'_absolute_error'].mean(),mean_target=sub.target.mean(),mean_exact_similarity=sub.exact_train_similarity.mean()))
        for measure in ['approx_train_similarity','exact_train_similarity']:
            q=pd.qcut(pred[measure],4,labels=False,duplicates='drop')
            for label,sub in pred.groupby(q):
                novelty.append(dict(split=s,model=model,measure=measure,quartile=int(label)+1,n=len(sub),mae=sub[model+'_absolute_error'].mean(),mean_similarity=sub[measure].mean()))
            rho,p=spearmanr(pred[measure],pred[model+'_absolute_error']); correlations.append(dict(split=s,model=model,measure=measure,spearman_rho=rho,p_value=p))
    pred.to_csv(OUT/f'exact_novelty_predictions_{s}.csv',index=False)
    results[s]=pred
    print(s,'exact similarity complete',pred[['exact_train_similarity','approx_train_similarity']].mean().to_dict(),flush=True)
for name,rows in [('split_overlap',overlap),('shared_scaffold_error',audit),('novelty_quartiles',novelty),('novelty_correlations',correlations)]:
    pd.DataFrame(rows).to_csv(OUT/f'{name}.csv',index=False)
m=results[splits[0]].merge(results[splits[1]],on='smiles',suffixes=('_random','_scaffold'),validate='one_to_one')
assert np.allclose(m.target_random,m.target_scaffold)
m['similarity_change']=m.exact_train_similarity_scaffold-m.exact_train_similarity_random
rng=np.random.default_rng(42); boot=[]
for model in ['rf','dmpnn']:
    x=m[f'{model}_absolute_error_random'].to_numpy(); y=m[f'{model}_absolute_error_scaffold'].to_numpy(); delta=y-x
    vals=np.array([delta[rng.integers(0,len(delta),len(delta))].mean() for _ in range(5000)])
    rho,p=spearmanr(m.similarity_change,delta)
    boot.append(dict(model=model,n=len(m),random_mae=x.mean(),scaffold_mae=y.mean(),mae_change=delta.mean(),relative_change_pct=100*delta.mean()/x.mean(),paired_bootstrap_low=np.quantile(vals,.025),paired_bootstrap_high=np.quantile(vals,.975),fraction_error_increased=(delta>0).mean(),spearman_similarity_change_vs_error_change=rho))
    m[f'{model}_error_change']=delta
m.to_csv(OUT/'matched_molecules.csv',index=False)
pd.DataFrame(boot).to_csv(OUT/'matched_bootstrap.csv',index=False)
q=pd.DataFrame(novelty); q=q[q.measure=='exact_train_similarity']
fig,ax=plt.subplots(figsize=(8,5))
for (s,model),group in q.groupby(['split','model']):
    ax.plot(group.quartile,group.mae,marker='o',label=f'{model} / {s}')
ax.set(xticks=[1,2,3,4],xlabel='Exact training similarity quartile (1 = most novel)',ylabel='MAE',title='Error vs exact training-set familiarity'); ax.legend(); fig.tight_layout(); fig.savefig(OUT/'exact_novelty_mae.png',dpi=160); plt.close(fig)
fig,ax=plt.subplots(figsize=(8,5))
for s,pred in results.items(): ax.hist(pred.exact_train_similarity,bins=np.linspace(0,1,41),density=True,histtype='step',linewidth=2,label=s)
ax.set(xlabel='Maximum Morgan Tanimoto similarity to full training set',ylabel='Density',title='Structural shift in the two test splits'); ax.legend(); fig.tight_layout(); fig.savefig(OUT/'exact_similarity_distribution.png',dpi=160); plt.close(fig)
for x in [pd.DataFrame(overlap),pd.DataFrame(audit),q,pd.DataFrame(correlations),pd.DataFrame(boot)]: print(x.to_string(index=False))
