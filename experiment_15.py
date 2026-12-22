"""Experiment 15: controlled topology-augmented Chemprop 2.3.1 D-MPNN.

The original data partitions, seed set and training hyperparameters are retained.
All 18 graph descriptors from Exp12 are fixed, not selected based on test performance.
Only the training portion is used to fit the descriptor scaler.
"""
import argparse
import hashlib
import gc
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from importlib.metadata import version, PackageNotFoundError

import numpy as np

TARGET = "similarity_Albuterol"
SPLITS = ["authors_random", "scaffold_disjoint"]
SEEDS = [42, 43, 44]
MODELS = ["baseline", "topology"]
PARTS = ["train", "val", "test"]
DESCRIPTORS = [
    "atoms", "bonds", "mean_degree", "max_degree", "degree_1_fraction",
    "degree_3plus_fraction", "components", "diameter", "radius", "mean_distance",
    "cycle_rank", "ring_count", "aromatic_ring_count", "fused_ring_pairs",
    "articulation_fraction", "bridge_fraction", "algebraic_connectivity", "laplacian_max",
]
COUNTS = {"authors_random": [10000, 2000, 9999],
          "scaffold_disjoint": [10236, 1977, 9786]}

def sha(p):
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()

def write_json(path, value):
    path = Path(path)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False))
    tmp.replace(path)

def input_hashes(root):
    return {str(p.relative_to(root)): sha(p) for p in sorted(root.rglob("*.csv"))}

def load_and_prepare(root, out, quick=False, splits=SPLITS):
    """Join descriptor rows by exact SMILES, preserve partitions and row order."""
    import csv
    # Compact lookup: all descriptors are already computed from each isolated molecule.
    ids, scaf, rows = {}, [], []
    with (root/"topology_descriptors.csv").open(newline="") as f:
        reader=csv.DictReader(f)
        assert set(reader.fieldnames)=={"smiles","scaffold",*DESCRIPTORS}
        for row in reader:
            assert row["smiles"] not in ids
            ids[row["smiles"]]=len(scaf)
            scaf.append(row["scaffold"])
            rows.append([float(row[c]) for c in DESCRIPTORS])
    features=np.asarray(rows,dtype=np.float64)
    del rows
    assert len(ids)==21999 and features.shape==(21999,18) and np.isfinite(features).all()
    output, split_test = {}, {}
    for split in splits:
        folder=out/"prepared"/split; folder.mkdir(parents=True,exist_ok=True)
        all_rows, partitions, keys, chosen_features = {}, {}, {}, {}
        for part,n in zip(PARTS,COUNTS[split]):
            with (root/"splits"/f"{split}_{part}.csv").open(newline="") as f:
                reader=csv.DictReader(f)
                assert reader.fieldnames==["smiles",TARGET]
                raw=[(r["smiles"],float(r[TARGET])) for r in reader]
            assert len(raw)==n and len({r[0] for r in raw})==n
            assert all(m in ids and np.isfinite(y) for m,y in raw)
            keys[part]={ids[m] for m,_ in raw}
            if quick:
                idx=np.random.default_rng(42).choice(n,size={"train":120,"val":64,"test":64}[part],replace=False)
                raw=[raw[i] for i in idx]
            all_rows[part]=raw
            chosen_features[part]=features[[ids[m] for m,_ in raw]]
        assert not (keys["train"] & keys["val"] or keys["train"] & keys["test"] or keys["val"] & keys["test"])
        assert len(set.union(*keys.values()))==len(ids)
        if split=="scaffold_disjoint":
            groups={part:{scaf[i] for i in keys[part]} for part in PARTS}
            assert not (groups["train"] & groups["val"] or groups["train"] & groups["test"] or groups["val"] & groups["test"])
        train_mean=chosen_features["train"].mean(axis=0)
        train_var=chosen_features["train"].var(axis=0)
        train_scale=np.sqrt(train_var)
        train_scale[train_scale==0]=1.0
        scaled={part:((chosen_features[part]-train_mean)/train_scale).astype(np.float32) for part in PARTS}
        assert all(np.isfinite(v).all() for v in scaled.values())
        # Chemprop supports extra descriptor NPZs with a single combined file + explicit split.
        with (folder/"combined.csv").open("w",newline="") as f:
            w=csv.writer(f); w.writerow(["smiles",TARGET,"partition"])
            for part in PARTS:
                w.writerows((m,y,part) for m,y in all_rows[part])
        np.savez_compressed(folder/"combined_descriptors.npz",np.concatenate([scaled[part] for part in PARTS]))
        for part in ["val","test"]:
            with (folder/f"{part}.csv").open("w",newline="") as f:
                w=csv.writer(f); w.writerow(["smiles",TARGET]); w.writerows(all_rows[part])
            np.savez_compressed(folder/f"{part}_descriptors.npz",scaled[part])
        write_json(folder/"descriptor_scaler.json",{"fit_partition":"train","columns":DESCRIPTORS,
            "training_rows":len(all_rows["train"]),"mean":train_mean.tolist(),"scale":train_scale.tolist(),
            "variance":train_var.tolist(),"constant_training_features":[f for f,v in zip(DESCRIPTORS,train_var) if v==0]})
        write_json(folder/"partition_manifest.json",{"counts":{part:len(all_rows[part]) for part in PARTS},
            "ordered_smiles_sha256":{part:hashlib.sha256("\n".join(m for m,_ in all_rows[part]).encode()).hexdigest() for part in PARTS},
            "descriptor_rows":sum(len(all_rows[part]) for part in PARTS),"descriptor_columns":DESCRIPTORS,
            "train_val_test_overlap":False,"scaffold_disjoint_checked":split=="scaffold_disjoint"})
        split_test[split]=keys["test"]; output[split]=folder
        print(split,{part:len(all_rows[part]) for part in PARTS},flush=True)
        del all_rows, chosen_features, scaled, keys
        gc.collect()
    if set(splits)==set(SPLITS): assert len(split_test[SPLITS[0]] & split_test[SPLITS[1]])==4471
    return output


def run_command(cmd, log):
    """Log subprocess output while showing progress in notebook/terminal."""
    with Path(log).open("w", encoding="utf-8") as f:
        f.write("COMMAND: " + repr(cmd) + "\n")
        f.flush()
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             text=True, encoding="utf-8", errors="replace", bufsize=1)
        assert p.stdout is not None
        try:
            for line in p.stdout:
                f.write(line)
                # Avoid thousands of progress-bar fragments in notebooks.
                if not any(v in line for v in ("it/s", "s/it", "█", "Predicting DataLoader")):
                    print(line.rstrip(), flush=True)
            p.wait()
            if p.returncode:
                raise subprocess.CalledProcessError(p.returncode, cmd)
        except BaseException:
            if p.poll() is None:
                p.terminate()
                try: p.wait(timeout=15)
                except subprocess.TimeoutExpired: p.kill()
            raise

def verify_saved_splits(folder, model_dir):
    import pandas as pd
    """Check Chemprop's actual saved row indices if present; fail on mismatch."""
    candidates = list(model_dir.rglob("splits.json"))
    if not candidates:
        raise RuntimeError("Chemprop did not save splits.json; cannot verify the split.")
    combined = pd.read_csv(folder / "combined.csv")
    def expand(value):
        if isinstance(value, list): return set(int(x) for x in value)
        ids = set()
        for s in str(value).split(","):
            if "-" in s:
                a,b = map(int,s.split("-")); ids.update(range(a,b+1))
            else: ids.add(int(s))
        return ids
    for f in candidates:
        raw = json.loads(f.read_text())
        groups = raw if isinstance(raw, list) else [raw]
        for group in groups:
            for part in PARTS:
                expected = set(np.flatnonzero(combined.partition.to_numpy() == part).tolist())
                if part not in group or expand(group[part]) != expected:
                    raise AssertionError(f"{f}: actual {part} indices do not match intended partition")

def accuracy(y,pred):
    y, pred = np.asarray(y,float), np.asarray(pred,float)
    error = pred-y
    denom=(np.square(y-y.mean())).sum()
    return {"mae": float(np.abs(error).mean()), "rmse": float(np.sqrt(np.square(error).mean())),
            "r2": float(1-np.square(error).sum()/denom) if denom>0 else float("nan"),
            "bias": float(error.mean())}

def read_prediction(path, truth):
    import pandas as pd
    frame = pd.read_csv(path)
    if "smiles" not in frame or frame.smiles.tolist() != truth.smiles.tolist():
        raise AssertionError("Prediction SMILES do not align with the exact test row ordering")
    if TARGET not in frame:
        raise AssertionError(f"Missing prediction column {TARGET}: {frame.columns.tolist()}")
    yhat = pd.to_numeric(frame[TARGET], errors="raise").to_numpy(float)
    assert np.isfinite(yhat).all()
    return yhat

def train_one(out, folder, split, seed, model, epochs, accelerator, quick, hashes):
    import pandas as pd
    run = out / "runs" / split / f"seed_{seed}" / model
    run.mkdir(parents=True, exist_ok=True)
    model_dir = run / "models"
    eval_file = run / "evaluation_predictions.csv"
    manifest_path = run / "complete.json"
    cmd = ["chemprop", "train", "--data-path", str(folder / "combined.csv"),
           "--splits-column", "partition", "--smiles-columns", "smiles",
           "--target-columns", TARGET, "--task-type", "regression",
           "--output-dir", str(model_dir), "--epochs", str(epochs), "--batch-size", "64",
           "--message-hidden-dim", "300", "--depth", "3", "--dropout", "0.1",
           "--num-workers", "0", "--pytorch-seed", str(seed),
           "--accelerator", accelerator, "--devices", "1"]
    pred_cmd = ["chemprop", "predict", "--test-path", str(folder / "test.csv"),
                "--model-paths", str(model_dir), "--preds-path", str(run / "predictions.csv"),
                "--smiles-columns", "smiles", "--accelerator", accelerator,
                "--devices", "1", "--batch-size", "64", "--num-workers", "0"]
    if model == "topology":
        # The NPZ rows are already standardized with a training-only scaler.
        cmd.extend(["--descriptors-path", str(folder / "combined_descriptors.npz"), "--no-descriptor-scaling"])
        pred_cmd.extend(["--descriptors-path", str(folder / "test_descriptors.npz")])
    spec = {"split": split, "seed": seed, "model": model, "quick": quick, "epochs": epochs,
            "chemprop": version("chemprop"), "train": cmd, "predict": pred_cmd,
            "inputs": hashes, "prepared_data_sha256": sha(folder / "combined.csv"),
            "descriptor_sha256": sha(folder / "combined_descriptors.npz") if model == "topology" else None}
    truth = pd.read_csv(folder / "test.csv")
    if manifest_path.exists():
        prior = json.loads(manifest_path.read_text())
        if prior["spec"] != spec or not eval_file.exists() or sha(eval_file) != prior["evaluation_sha256"]:
            raise RuntimeError(f"Completed run differs from requested configuration: {run}. Use a new output path.")
        pred = pd.read_csv(eval_file)
        assert pred.smiles.tolist() == truth.smiles.tolist()
        print("Reusing verified completed run:", split, seed, model, flush=True)
        return prior["metrics"]
    # If interrupted after training, re-run only this incomplete job.
    if model_dir.exists(): shutil.rmtree(model_dir)
    if (run / "predictions.csv").exists(): (run / "predictions.csv").unlink()
    start = time.time()
    print(f"\nTRAIN {split} | seed {seed} | {model}", flush=True)
    run_command(cmd, run / "train.log")
    verify_saved_splits(folder, model_dir)
    run_command(pred_cmd, run / "predict.log")
    pred = read_prediction(run / "predictions.csv", truth)
    y = truth[TARGET].to_numpy(float)
    pd.DataFrame({"smiles": truth.smiles, "target": y, "prediction": pred,
                  "absolute_error": np.abs(y-pred)}).to_csv(eval_file, index=False)
    metric = {"split": split, "seed": seed, "model": model, "n": len(truth),
              **accuracy(y, pred), "runtime_seconds": time.time()-start}
    write_json(manifest_path, {"spec": spec, "metrics": metric, "evaluation_sha256": sha(eval_file)})
    print("RESULT", metric, flush=True)
    return metric

def bootstrap_by_scaffold(values, scaffolds, seed=42, reps=2000):
    import pandas as pd
    a = pd.DataFrame({"values": np.asarray(values), "scaffold": np.asarray(scaffolds)})
    g = a.groupby("scaffold")["values"].agg(["sum", "count"])
    rng = np.random.default_rng(seed)
    sums, counts = g["sum"].to_numpy(), g["count"].to_numpy()
    result = []
    for _ in range(reps):
        idx = rng.integers(0,len(g),size=len(g))
        result.append(sums[idx].sum()/counts[idx].sum())
    return (float(np.mean(values)), *np.quantile(result, [0.025, 0.975]).tolist(), len(g))

def summarize(root, out, quick=False):
    import pandas as pd
    """Evaluate all paired runs, using the held-out targets only here."""
    seeds = [42] if quick else SEEDS
    desc = pd.read_csv(root / "topology_descriptors.csv", keep_default_na=False)[["smiles", "scaffold"]]
    seed_rows, ensemble_rows, novelty_rows, all_ens, paired_rows = [], [], [], {}, []
    for split in SPLITS:
        ref = pd.read_csv(root / "reference" / ("ensemble_predictions_random.csv" if split=="authors_random" else "ensemble_predictions_scaffold_disjoint.csv"))
        ref = ref[["smiles", "target", "exact_train_similarity", "novelty_quartile"]]
        for model in MODELS:
            pred_cols = []
            base = pd.read_csv(out / "prepared" / split / "test.csv").rename(columns={TARGET:"target"})
            for seed in seeds:
                run = out / "runs" / split / f"seed_{seed}" / model
                meta = json.loads((run / "complete.json").read_text())
                p = pd.read_csv(run / "evaluation_predictions.csv")
                assert sha(run / "evaluation_predictions.csv") == meta["evaluation_sha256"]
                assert p.smiles.tolist() == base.smiles.tolist()
                assert np.allclose(p.target, base.target, atol=1e-12)
                pred_cols.append(p.prediction.to_numpy())
                seed_rows.append(meta["metrics"])
            preds = np.column_stack(pred_cols)
            ens = base.merge(ref.rename(columns={"target":"reference_target"}), on="smiles", how="left", validate="one_to_one", sort=False)
            assert ens.novelty_quartile.notna().all() and np.allclose(ens.target,ens.reference_target,atol=1e-12,rtol=0)
            ens = ens.drop(columns="reference_target")
            ens = ens.merge(desc, on="smiles", how="left", validate="one_to_one", sort=False)
            for i,seed in enumerate(seeds): ens[f"prediction_{seed}"] = preds[:,i]
            ens["ensemble_mean"] = preds.mean(axis=1)
            ens["sigma"] = preds.std(axis=1, ddof=0)
            ens["absolute_error"] = np.abs(ens.target-ens.ensemble_mean)
            ens["covered_95_raw"] = ens.absolute_error <= 1.96 * ens.sigma
            def ens_metrics(d):
                return {**accuracy(d.target.to_numpy(), d.ensemble_mean.to_numpy()),
                        "mean_sigma": float(d.sigma.mean()),
                        "raw_95_coverage": float(d.covered_95_raw.mean()) if not quick else np.nan,
                        "spearman_sigma_error": float(d.sigma.rank().corr(d.absolute_error.rank()))
                         if d.sigma.nunique()>1 and d.absolute_error.nunique()>1 else np.nan}
            ensemble_rows.append({"split":split,"model":model,"n":len(ens),**ens_metrics(ens)})
            for q,grp in ens.groupby("novelty_quartile", sort=True):
                novelty_rows.append({"split":split,"model":model,"novelty_quartile":q,"n":len(grp),**ens_metrics(grp)})
            ens.to_csv(out / f"ensemble_{split}_{model}.csv", index=False)
            all_ens[(split,model)] = ens
        a,b = (all_ens[(split,m)] for m in MODELS)
        assert a.smiles.tolist() == b.smiles.tolist()
        delta = b.absolute_error-a.absolute_error
        mean,low,high,k = bootstrap_by_scaffold(delta, a.scaffold)
        paired_rows.append({"comparison":split,"n":len(a),"scaffold_groups":k,
                           "baseline_value":a.absolute_error.mean(),"topology_value":b.absolute_error.mean(),
                           "topology_minus_baseline_mae":mean,"bootstrap_low":low,"bootstrap_high":high})
    seeds_df = pd.DataFrame(seed_rows)
    seeds_df.to_csv(out / "seed_metrics.csv",index=False)
    seeds_df.groupby(["split","model"])[["mae","rmse","r2","bias"]].agg(["mean","std"]).to_csv(out / "seed_summary.csv")
    paired = seeds_df.pivot(index=["split","seed"], columns="model", values="mae").reset_index()
    paired["topology_minus_baseline_mae"] = paired.topology-paired.baseline
    paired["relative_change_pct"] = 100*paired.topology_minus_baseline_mae/paired.baseline
    paired.to_csv(out / "paired_seed_deltas.csv",index=False)
    ensemble = pd.DataFrame(ensemble_rows)
    ensemble.to_csv(out / "ensemble_metrics.csv",index=False)
    pd.DataFrame(novelty_rows).to_csv(out / "novelty_metrics.csv",index=False)
    # Same SMILES across the two test splits: compare split gap for each model.
    cols=["smiles","target","scaffold","absolute_error","sigma","exact_train_similarity","novelty_quartile"]
    matched = None
    for (split,model),frame in all_ens.items():
        temp=frame[cols].rename(columns={c:f"{split}_{model}_{c}" for c in cols if c!="smiles"})
        matched = temp if matched is None else matched.merge(temp,on="smiles",how="inner",validate="one_to_one",sort=False)
    if not quick: assert len(matched)==4471
    if len(matched):
        for model in MODELS:
            matched[f"{model}_gap"] = matched[f"scaffold_disjoint_{model}_absolute_error"] - matched[f"authors_random_{model}_absolute_error"]
        matched["topology_minus_baseline_gap"] = matched.topology_gap - matched.baseline_gap
        mean,low,high,k=bootstrap_by_scaffold(matched.topology_minus_baseline_gap,matched.authors_random_baseline_scaffold)
        paired_rows.append({"comparison":"matched_scaffold_minus_random_gap","n":len(matched),
                            "scaffold_groups":k,"baseline_value":matched.baseline_gap.mean(),"topology_value":matched.topology_gap.mean(),
                            "topology_minus_baseline_mae":mean,"bootstrap_low":low,"bootstrap_high":high})
        matched.to_csv(out / "matched_test_gap.csv",index=False)
    pd.DataFrame(paired_rows).to_csv(out / "paired_ensemble_bootstrap.csv",index=False)
    if not quick:
        history=pd.read_csv(root/"reference"/"historical_seed_metrics.csv").rename(columns={"mae":"historical_mae"})
        h=seeds_df.query("model == 'baseline'").merge(history[["seed","split","historical_mae"]],on=["seed","split"],validate="one_to_one")
        h["rerun_minus_historical_mae"]=h.mae-h.historical_mae
        h.to_csv(out/"historical_baseline_check.csv",index=False)
    return ensemble, pd.DataFrame(paired_rows)

def plot_results(out):
    import pandas as pd
    ensemble=pd.read_csv(out/"ensemble_metrics.csv")
    novelty=pd.read_csv(out/"novelty_metrics.csv")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors={"baseline":"#5276A7","topology":"#D88436"}
    fig,ax=plt.subplots(figsize=(7.2,4.6))
    for i,s in enumerate(SPLITS):
        d=ensemble[ensemble.split==s].set_index("model")
        for j,m in enumerate(MODELS):
            v=d.loc[m,"mae"]
            x=i+(j-.5)*.32
            ax.bar(x,v,.29,color=colors[m],label=m if i==0 else None)
            ax.text(x,v,f"{v:.5f}",ha="center",va="bottom",fontsize=9)
    ax.set_xticks([0,1],["Random","Scaffold-disjoint"])
    ax.set_ylabel("Ensemble MAE (lower is better)"); ax.legend()
    ax.set_title("Experiment 15: D-MPNN with and without topology")
    ax.set_ylim(0,ensemble.mae.max()*1.18)
    fig.tight_layout(); fig.savefig(out/"ensemble_mae.png",dpi=180); plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(10,4.5),sharey=True)
    for ax,s in zip(axes,SPLITS):
        d=novelty.query("split == @s")
        for m in MODELS:
            q=d[d.model==m].sort_values("novelty_quartile")
            ax.plot(q.novelty_quartile,q.mae,marker="o",label=m,color=colors[m])
        ax.tick_params(axis="x",rotation=30); ax.set_title(s.replace("_"," ")); ax.legend()
    axes[0].set_ylabel("Ensemble MAE"); fig.tight_layout(); fig.savefig(out/"novelty_mae.png",dpi=180); plt.close(fig)


def create_archive(out, archive, quick=False):
    """Compact results archive without heavy models; full checkpoints remain in OUT."""
    import zipfile
    archive=Path(archive)
    archive.parent.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(archive,"w",zipfile.ZIP_DEFLATED) as z:
        for p in sorted(out.rglob("*")):
            if not p.is_file(): continue
            rel=p.relative_to(out)
            if ("models" in rel.parts and p.name not in {"splits.json", "config.toml"}) or p.suffix.lower()==".npz" or p.name=="combined.csv": continue
            z.write(p,str(rel))
    with zipfile.ZipFile(archive) as z: assert z.testzip() is None
    print("Saved output archive:",archive,flush=True)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--input-root",type=Path,required=True)
    p.add_argument("--output-root",type=Path,required=True)
    p.add_argument("--archive",type=Path)
    p.add_argument("--quick",action="store_true")
    p.add_argument("--prepare-only",action="store_true")
    p.add_argument("--plot-only",action="store_true",help="Regenerate plots from completed CSVs")
    p.add_argument("--accelerator",choices=["auto","gpu","cpu"],default="auto")
    args=p.parse_args()
    root=args.input_root.resolve();out=args.output_root.resolve()
    out.mkdir(parents=True,exist_ok=True)
    if args.plot_only:
        plot_results(out)
        return
    hashes=input_hashes(root)
    lock={"quick":args.quick,"input_sha256":hashes,"descriptor_columns":DESCRIPTORS}
    lockpath=out/"input_manifest.json"
    if lockpath.exists() and json.loads(lockpath.read_text())!=lock:
        raise RuntimeError("Output directory contains incompatible inputs or smoke/full mode. Use a new directory.")
    write_json(lockpath,lock)
    folders=load_and_prepare(root,out,args.quick)
    if args.prepare_only: return
    import torch
    import pandas as pd
    if version("chemprop")!="2.3.1": raise RuntimeError("Install Chemprop 2.3.1")
    if not shutil.which("chemprop"): raise RuntimeError("chemprop CLI not found")
    accelerator=("gpu" if torch.cuda.is_available() else "cpu") if args.accelerator=="auto" else args.accelerator
    if accelerator=="gpu" and not torch.cuda.is_available(): raise RuntimeError("GPU requested but CUDA is unavailable. Select a GPU runtime.")
    if not args.quick and accelerator=="cpu":
        print("WARNING: full training on CPU may take a long time; GPU is recommended.",flush=True)
    epochs=3 if args.quick else 12 # Chemprop default warmup is 2 epochs
    seeds=[42] if args.quick else SEEDS
    rows=[]
    packages={}
    for pkg in ["chemprop","rdkit","torch","lightning","numpy","pandas","scikit-learn","scipy"]:
        try: packages[pkg]=version(pkg)
        except PackageNotFoundError: packages[pkg]=None
    write_json(out/"experiment_metadata.json", {"experiment":15,"mode":"SMOKE_ONLY" if args.quick else "FULL",
        "seeds":seeds,"epochs":epochs,"splits":SPLITS,"models":MODELS,"accelerator":accelerator,
        "gpu":torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "versions":packages,"architecture":"D-MPNN plus 18 fixed standardized global descriptors concatenated after aggregation",
        "input_sha256":hashes,"descriptor_scaling":"Z-score scaler fitted on each train split only; no Chemprop double scaling",
        "caveats":["Same historical test sets; not independent prospective validation.",
                   "Features include molecular size and are correlated; no size-only ablation.",
                   "Three seeds characterize optimization variation, not independent dataset replicates.",
                   "Raw sigma intervals are diagnostic, not calibrated uncertainty.",
                   "Bootstrap resamples scaffold clusters; descriptive paired test-pool uncertainty, not independent validation."]})
    for seed in seeds:
        for split in SPLITS:
            for model in MODELS:
                rows.append(train_one(out,folders[split],split,seed,model,epochs,accelerator,args.quick,hashes))
                pd.DataFrame(rows).to_csv(out/"seed_metrics_progress.csv",index=False)
    ens, paired=summarize(root,out,args.quick)
    print(ens.to_string(index=False),flush=True)
    print(paired.to_string(index=False),flush=True)
    # Isolate plotting so a plotting failure cannot destroy or block trained result delivery.
    plot_status = subprocess.run([sys.executable,str(Path(__file__).resolve()),"--input-root",str(root),"--output-root",str(out),"--plot-only"]).returncode
    if plot_status: print("Plots could not be generated; metrics and predictions are complete.",flush=True)
    if args.archive: create_archive(out,args.archive,args.quick)
if __name__=="__main__": main()
