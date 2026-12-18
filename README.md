# PhaCLTax
PhaCLTax is a dual-stream contrastive learning framework for phage taxonomic classification. It integrates nucleotide-composition representations learned from frequency chaos game representations (FCGRs) with protein-derived functional representations learned using GraphSAGE.

The framework supports inductive prediction by mapping query proteins to a fixed reference protein-cluster vocabulary and connecting query contigs to reference nodes without retraining the model.

This repository provides code and resources for:
- Five-fold cross-validation, final model training, and independent testing under the genome-disjoint setting.
- Prediction of PALACE-derived phage sequences using the expanded model.
- Reference workflows for preparing and predicting new sequences.

## 1. Requirements
The experiments were conducted on Linux using NVIDIA A100 GPUs.
The main Python dependencies are:
- PyTorch
- PyTorch Geometric
- SciPy
- scikit-learn
- Biopython

Install PyTorch and PyTorch Geometric with versions compatible with your CUDA environment. The remaining dependencies can be installed using:
```pip install numpy scipy pandas scikit-learn biopython openpyxl```

**Prodigal** and **MMseqs2** are additionally required for processing new sequences or rebuilding functional features. They are not required when reproducing predictions from the supplied preprocessed features.

Run all commands below from the project root.
## 2. Data and resource preparation

Selected datasets and trained model resources associated with this work are archived on Zenodo: https://doi.org/10.5281/zenodo.25291542. The record will be made publicly available upon acceptance of the manuscript. A private access link is available to editors and reviewers upon request.

Download and extract the resources into the project root, preserving the original relative directory structure.

Some scripts and metadata files retain paths from the original development environment, ```/home/XXX/PhaTCL-Inference```. Update these paths to match your local project location before running the corresponding workflows.

Precomputed functional features and reference graphs are provided for the supported reproduction workflows. Therefore, ORF prediction, protein mapping, and reference graph construction do not need to be repeated.

## 3. Genome-disjoint experiments
#### Workflow

1.Load the supplied contig sequences, labels, functional features, and reference graph.
2. Perform five-fold cross-validation using the supplied fixed folds.
3. Determine the final training duration from the mean best validation epoch across the five folds.
4. Train the final model using all training contigs.
5. Evaluate the final model on the independent test contigs.
#### Required data

For each contig length, the main inputs are organized as:
```
data/contigs/2000/
├── final_train/
│   ├── sequences.fasta
│   ├── labels.csv
│   ├── node_features_sparse.npz
│   └── contig_ids.npy
├── test/
│   ├── sequences.fasta
...
├── fold1/
│   ├── train/labels.csv
│   └── val/labels.csv
...
```
The corresponding reference graph is stored under:
```
data/graphs/2000/k10/
├── edge_index.npy
└── contig_ids.npy
```
#### Example: 2-kbp contigs
```Dual-CL``` is the code identifier for the complete PhaCLTax model. The following command runs five-fold cross-validation, final training, and independent testing:
```
CUDA_VISIBLE_DEVICES=0 \
PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" \
python -u scripts/run_genome_disjoint_experiments.py \
  --experiment-name genome_disjoint \
  --contig-length 2000 \
  --variants Dual-CL \
  --mode all \
  --other-max-epochs 600 \
  --lambda-proto 0.1 \
  --lambda-cross 0.1 \
  --temperature 0.1 \
  --k 10 \
  --seed 42 \
  --device cuda:0
  ```
The complete model uses full-batch training. Cross-validation runs without early stopping and records the epoch with the highest validation Macro-F1. Final training uses the rounded mean of these selected epochs.

The script retains the legacy ```--experiment-name``` argument, but this genome-disjoint entry point writes results to ```results/genome_disjoint/```.

For other lengths and other variants, change ```--contig-length``` and ```--variants``` accordingly.

#### Outputs

Results are saved under: results/genome_disjoint/2000/Dual-CL/
Principal outputs include:
- cv_summary.json: five-fold cross-validation summary.
- ablation_final.pth: final model checkpoint.
- final_training_history.csv: final training history.
- independent_test_metrics.json: independent test metrics.
- independent_test_predictions.csv: independent test predictions.

Completed stages are skipped when their output markers already exist. Use a clean output directory when performing a fresh reproduction run.

## 4. PALACE sequence prediction
#### Workflow

The PALACE application uses an expanded model trained on 40 families. Its reference resources comprise 3,449 genomes and 36,724 protein clusters.

For the supplied PALACE sequences:
1.Load the precomputed query functional profiles.
2. Construct query-to-reference neighbor assignments, with message-passing edges directed from reference nodes to query nodes.
3. Compute FCGR representations from the query FASTA.
4. Predict family labels and confidence scores using the expanded model.

The model, protein-cluster vocabulary, and reference graph remain fixed during prediction.
Required resources
The final checkpoint is:
```checkpoints/family_expansion/10000/Dual-CL/ablation_final.pth```

Reference inputs are stored under:
```
data/family_expansion/features/10000/train/
data/family_expansion/graphs/10000/k10/
data/family_expansion/reference/clusters/
```
#### Full-sequence prediction
The query sequences and metadata are:
```
data/casestudy/PALACE/Caudoviricetes_phage3504.fa
data/casestudy/PALACE/Caudoviricetes_all_Accession3504.xlsx
```
The prepared query directory must contain:
```
results/family_expansion/PALACE/full_sequence/
├── manifest.json
├── contig_ids.npy
└── node_features_sparse.npz
```
Run:
```
CUDA_VISIBLE_DEVICES=0 python -u \
  scripts/family_expansion/14_predict_palace.py \
  --device cuda
```
Predictions are saved to:
```
results/family_expansion/PALACE/full_sequence/predictions.csv
```
#### Optional: 10-kbp fragment prediction
The supplied fragment set contains five sampled fragments per parent sequence, totaling 17,520 fragments.

Required sequences and metadata are:
```
data/casestudy/PALACE/windows_10000_seed42/sequences.fasta
data/casestudy/PALACE/windows_10000_seed42/window_metadata.csv
```
The prepared query directory is:
```
results/family_expansion/PALACE/windows_10000_seed42/
```
Run:
```
CUDA_VISIBLE_DEVICES=0 python -u \
  scripts/family_expansion/17_predict_palace_windows.py \
  --device cuda
```
Predictions are saved to:
```
results/family_expansion/PALACE/windows_10000_seed42/predictions.csv
```
Confidence scores are not calibrated probabilities of correctness. These PALACE commands perform classification without applying unknown-family rejection.

## 5. Preparing new sequences with the expanded model
New sequences can be processed using the same reference system. Retraining is unnecessary when predicting within this existing target set.
#### Workflow

1.Prepare the query FASTA. Use unique sequence identifiers.
2. Predict query ORFs. Use Prodigal in metagenomic mode and retain the protein-to-contig correspondence.
3. Map query proteins. Search against the expanded reference protein database using the same settings as reference preparation:
```
Minimum sequence identity: 0.2  Coverage: 0.5  Coverage mode: 0
```
4.Construct functional profiles. Map qualifying best-hit reference proteins to the fixed cluster indices and construct binary contig-by-cluster features.
5. Perform inductive prediction. Connect query profiles to reference neighbors and classify using the fixed model.

Relevant preparation and prediction implementations are provided in:
```
scripts/family_expansion/13_prepare_palace.py
scripts/family_expansion/14_predict_palace.py
```

These scripts were written for the PALACE experiment. For a different dataset, adapt the input/output paths, query-count checks, and metadata handling. The current release documents a staged workflow rather than a general-purpose single-command FASTA interface.

Processing new sequences additionally requires the expanded reference protein search database:
```
data/family_expansion/reference/search_db/
```
and the corresponding mapping resources:
```
data/family_expansion/reference/clusters/cluster_vocab.tsv
data/family_expansion/reference/clusters/reference_protein_to_cluster_index.tsv
```
The search database is unnecessary for the supplied PALACE predictions because their functional profiles have already been computed.

Use the vocabulary, cluster mapping, reference features, graph, and checkpoint from the same model bundle. Do not rebuild the vocabulary from query sequences. Extending the target family set requires rebuilding the relevant reference resources and training a corresponding model.

#### Custom reference datasets

The framework can be adapted to alternative reference genome collections. Changing the reference collection requires rebuilding the protein-cluster vocabulary, protein-to-cluster mapping, functional features, and reference graph, followed by training a corresponding model. For prediction with an existing checkpoint, use its matching reference resources.

## 6. Other evaluations
The manuscript additionally reports genus-disjoint generalization, unknown-family recognition, and representation analyses. Their experimental settings are described in the manuscript.

The documented runnable workflows in this release cover genome-disjoint evaluation and prediction of PALACE-derived sequences.

## 7. Data sources
Reference taxonomy and genome metadata were obtained from the ICTV Master Species List and Virus Metadata Resource, version MSL41.v1.

PALACE-derived metagenome-assembled phage sequences are available from: https://zenodo.org/records/19324783

## 8. Citation
Please cite the PhaCLTax paper when using this code or its associated resources.
