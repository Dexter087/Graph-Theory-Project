# Molecular Graph Neural Networks under Distribution Shift

Graph Theory mini-project, IIT Madras Zanzibar  
Team: Daksha Mothukuri, Arunya, Emmanuel Mukange

This project investigates molecular-property prediction reliability on unfamiliar chemical structures, limitations of ensemble disagreement, and graph-theoretic approaches to generalization and candidate selection. It is a partial reproduction and extension of Chen & Li (2025), not a reproduction of the full molecular generation pipeline.

## Experiment index

| Experiments | Code | Purpose |
|---|---|---|
| 1 | [Notebook](Experiment_01_Random_Forest.ipynb) | Morgan fingerprint random forest baseline and fixed random/scaffold splits |
| 2 | [Notebook](Experiment_02_DMPNN.ipynb) | Directed message passing neural network baseline |
| 3–5 | [Notebook](Experiments_03_05_Structural_Generalization.ipynb), [script](experiments_03_05.py) | Structural overlap, exhaustive familiarity, and paired error analysis |
| 6 | [Notebook](Experiment_06_Multiseed_DMPNN.ipynb) | Three independent initialization seeds per split |
| 7 | [Notebook](Experiment_07_Ensemble_Uncertainty.ipynb) | Ensemble uncertainty diagnostics |
| 8 | [Notebook](Experiment_08_Exploratory_Calibration.ipynb) | Exploratory held-out calibration |
| 9 | [Notebook](Experiment_09_Selective_Prediction.ipynb) | Risk–retention analysis |
| 10 | [Notebook](Experiment_10_Property_Extrapolation.ipynb) | Matched-size control versus target-restricted training |
| 11 | [Notebook](Experiment_11_Property_Extrapolation_Calibration.ipynb) | Extrapolation calibration and fixed-pool ranking |
| 12–14 | [Notebook](Experiments_12_14_Graph_Analysis.ipynb), [script](experiments_12_14.py) | Topology descriptors, spectral communities, and flow-constrained candidate selection |
| 15 | [Notebook](Experiment_15_Topology_Enhanced_DMPNN.ipynb), [script](experiment_15.py) | Controlled comparison of baseline and topology-enhanced D-MPNN |

## Why some experiments have both Python scripts and notebooks

Experiments 1–2 and 6–11 are implemented directly in Jupyter notebooks, so a separate Python file would simply duplicate the implementation.

Experiments 3–5, 12–14 and 15 retain both formats intentionally. The standalone Python scripts provide reusable, command-line implementations of the structural analysis, graph algorithms and training/evaluation pipeline. The companion notebooks provide the interactive workflow for setting up inputs, running the code, and inspecting outputs in Jupyter or Google Colab. The notebooks and scripts are complementary, not separate experiments.

## Reproduction

Use Python/Jupyter or Google Colab, with a CUDA-capable GPU for Chemprop training. Most notebooks have installation cells and describe exactly which preceding artifacts to upload. The notebooks' generated outputs were cleared for source control; retain the archived results and exact experiment inputs separately as supplementary materials.

- Experiment 1 downloads the original GuacaMol CSVs and creates the baseline and split artifact.
- Experiments 2 and 6 consume Experiment 1's archived splits. Experiments 3–5 use Experiment 1 and 2 predictions. The historical 3–5 notebook expects the supplementary archive named zip.zip containing zip/molecular_uq_exp02_outputs.zip.
- Experiments 7–9 consume earlier saved predictions and structural novelty outputs.
- Experiment 10 expects Experiment_10_Inputs.zip. Experiment 11 uses its output archive.
- Experiments 12–14 use the exact previous split CSVs, ensemble predictions, candidate rankings and metadata in the separate supplementary inputs package.
- Experiment 15 uses the exact saved split CSVs, topology descriptor table and reference predictions. Run the smoke test before the full training benchmark. The full run trains two models on two splits over three independent seeds (12 runs).

For the last two stages, place the appropriate supplementary inputs/ directory beside the corresponding script (use different working directories for stages 12–14 and 15). Install the matching dependencies, not both environments together.

Experiments 12–14:

    python -m pip install -r requirements-graph-analysis.txt
    python experiments_12_14.py --input-root inputs --output-root rerun_results

Experiment 15:

    python -m pip install -r requirements-training.txt
    python experiment_15.py --input-root inputs --output-root smoke_results --quick --accelerator gpu
    python experiment_15.py --input-root inputs --output-root results --accelerator gpu

The full training run uses Chemprop 2.3.1 and seeds 42, 43 and 44. Raw predictions, dataset copies, checkpoints, archives, and reports are deliberately not versioned here; only the selected aggregate results are included. Some stages need supplementary input files; cloning this repository alone does not provide those data.

## Selected results

The [selected_results](selected_results/) directory provides a compact set of original aggregate metrics and plots for all experiment stages, including the final topology-enhanced D-MPNN comparison. Complete archived outputs, raw predictions, and reproduction inputs are supplied separately in the course submission.

## References

Chen, L.-Y. and Li, Y.-P. (2025). *Uncertainty quantification with graph neural networks for efficient molecular design*. Nature Communications 16, 3262. https://doi.org/10.1038/s41467-025-58503-0

- Reference code: https://doi.org/10.5281/zenodo.14729022
- Original GuacaMol dataset: https://doi.org/10.6084/m9.figshare.7322252.v2

This is a fixed-pool retrospective study, not an implementation of the original paper's full genetic molecular-generation workflow. Ensemble disagreement is an empirical uncertainty proxy. The topology-enhanced model also changes the size of its prediction head; no parameter-matched control is claimed.
