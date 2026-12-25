# LeadNeuronGate

**Data-driven, lead-aware neuron gating for 12-lead ECG arrhythmia classification.**

LeadNeuronGate investigates parameter-free, lead-specific routing of hidden neuron activations in a multilayer perceptron (MLP). The notebook combines raw ECG waveform samples with extracted clinical features and compares three model sizes on seven beat classes from the St. Petersburg INCART 12-lead Arrhythmia Database.

## Methodology

- **Input:** 199 features per lead segment (180 waveform samples and 19 extracted metrics) and an ECG lead index.
- **Feature grouping:** Six consecutive waveform windows of 30 samples each plus 19 extracted features form 25 candidate groups.
- **Lead-aware selection:** The experimental design ranks groups using the drop in macro F1 under per-lead permutation, then selects the top 14 groups per lead.
- **Neuron gating:** Hidden neurons are assigned to groups in round-robin order. A lead-specific binary mask multiplies the dense activations; the custom layer adds no trainable parameters.
- **Classification:** Three hidden-layer configurations use ReLU activations and a seven-class softmax output.

## Recorded results

The following numbers are **saved notebook outputs**, not independently reproduced here. Parameter counts follow the displayed model summaries.

| Architecture | Parameters | Test accuracy | Macro F1 | Macro ROC-AUC |
|---|---:|---:|---:|---:|
| 128 → 64 → 32 | 36,167 | 99.46% | 0.7029 | 0.9838 |
| 256 → 128 → 64 | 92,807 | 99.52% | 0.7185 | 0.9902 |
| 512 → 256 → 128 | 267,527 | 99.54% | 0.7293 | 0.9892 |

The notebook includes classification reports, confusion matrices, and saved cross-validation / architecture-comparison summaries. Macro F1 is particularly useful here because the normal-beat class dominates the test set.

**Evaluation caveat:** The shown code uses a stratified random 80/20 split at the lead-segment row level (1,687,008 training rows and 421,752 test rows). It does not enforce patient- or recording-level separation, so the metrics should not be interpreted as evidence of generalization to unseen patients. This is research code, not a clinically validated diagnostic system.

## Repository contents

- `lead_neuron_gate_full.ipynb` — original experiment notebook with saved outputs.

## Dataset and dependencies

The underlying public ECG recordings are available from [PhysioNet: St. Petersburg INCART 12-lead Arrhythmia Database](https://physionet.org/content/incartdb/1.0.0/). The notebook expects a derived feature table and precomputed artifacts, which are not included in this repository:

- `stpetersburg_7class_lead_features.parquet` — preprocessed and labeled lead-segment features.
- `top_k_groups_per_lead.json` — lead-specific selected feature groups.
- `lead_gate_199_{128,256,512}_5fold_results.csv` — cross-validation summaries.
- `lead_gate_199_architecture_comparison.csv` and `lead_gate_199_architecture_comparison.png` — comparative results.
- Optional: `lead_feature_importance_heatmap.png` and `lead_gate_199_vs_standard_mlp_comparison.csv`.

## Getting started

```bash
git clone https://github.com/sagarnanii/Leadneuron-Gate.git
cd Leadneuron-Gate
python -m venv .venv
source .venv/bin/activate
pip install tensorflow numpy pandas pyarrow scikit-learn matplotlib seaborn jupyter
jupyter notebook lead_neuron_gate_full.ipynb
```

Use compatible Python and TensorFlow versions for your platform. A GPU is recommended for the full experiment. The notebook is preserved as supplied; it expects the variables `candidate_group_names`, `lead_group_map`, and `num_classes` to be initialized from the feature grouping, JSON and label encoding before training. Supply the derived data and supporting artifacts above before rerunning. The cross-validation cells read previously generated results rather than actually training each fold.

## Repository maintainer

Sagar Nalla — B.Tech Information Technology, IIIT Allahabad.
