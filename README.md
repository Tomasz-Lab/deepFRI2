# deepFRI2

[![GitHub](https://img.shields.io/badge/source-GitHub-303030.svg?style=flat-square)](https://github.com/Tomasz-Lab/deepFRI2)
[![Python](https://img.shields.io/badge/python-3.12-blue.svg?style=flat-square&logo=python)](https://www.python.org/)
[![License](https://img.shields.io/github/license/Tomasz-Lab/deepFRI2?style=flat-square)](https://github.com/Tomasz-Lab/deepFRI2/blob/main/LICENSE)
[![Issues](https://img.shields.io/github/issues/Tomasz-Lab/deepFRI2?style=flat-square)](https://github.com/Tomasz-Lab/deepFRI2/issues)

deepFRI2 is an upgraded version of the well-established [deepFRI](https://www.nature.com/articles/s41467-021-23303-9) (*Deep Functional Residue Identification*) framework for predicting protein function using [Gene Ontology](https://geneontology.org/) (GO) terms.

Like its predecessor, deepFRI2 operates in two complementary modes: sequence-based and sequence–structure-based. This dual approach enables robust functional inference in metagenomic settings — where protein structures are often unavailable — as well as structure-informed functional annotation when structural information is available.

- For training, fine-tuning and retraining, deepFRI2 leverages [deepFRI2-trainer](https://github.com/Tomasz-Lab/deepFRI2-trainer) repository (see its `README` for more details).
- For input generation, the model uses [FRIData](https://github.com/Tomasz-Lab/FRIdata), a scalable and efficient library for generating large, non-redundant protein datasets.

While maintaining similar input and output formats, the model architecture has been completely redesigned to incorporate recent advances in the field, particularly the use of protein language models as powerful representations of protein sequences. It consists of two submodules: sequence analyzer (utilizing ESM embeddings and lightweight attention pooling) and structural prober (processing distograms with shallow convolutional network). Signals from both models are merged using an ESM-conditioned gating mechanism. deepFRI2 outputs sequence-, structure-, and fusion-based predictions for each ontology (MF, CC, BP). The architecture is intentionally simple yet robust, enabling accurate functional annotation while maintaining high scalability and interpretability.

![deepFRI2 workflow](deepFRI2_workflow.png)

## Installation

### Prerequisites

- `conda` or `mamba`
- For **GPU** inference: an NVIDIA GPU with a driver supporting CUDA 12.6
- For **CPU** inference: no additional requirements

### Install deepFRI2

```bash
# Clone the repository
git clone https://github.com/Tomasz-Lab/deepFRI2.git
cd deepFRI2

# Create the environment (choose ONE)
conda env create -f environment-gpu.yml    # Recommended (GPU)
# conda env create -f environment-cpu.yml  # CPU-only

# Activate the environment
conda activate deepfri2

# Download the ESM-2 language model (~2.5 GB)
python src/deepFRI2/download_esm.py
```

### Notes

- GPU environment is named `deepfri2`, whereas CPU environment is named `deepfri2_cpu` (name can be changed in the corressponding `.yml` file).
- The deepFRI2 model checkpoints are already included under `params/<ontology>/`. Only the ESM-2 weights (downloaded in the last step) need to be fetched.
- Once the ESM-2 weights are downloaded, all inference runs entirely offline.

## Usage
 
Predict GO terms for a folder of protein structures (`.cif` / `.pdb`):

```bash
python src/deepFRI2/deepfri2.py --input path/to/structures
```

Or run the sequence model on a FASTA file of sequences (no structures needed):

```bash
python src/deepFRI2/deepfri2.py --input sequences.fasta
```

Options (run `python src/deepFRI2/deepfri2.py --help` for the full list):

| Flag | Description |
| --- | --- |
| `-i`, `--input` | Either a folder with `.cif` / `.pdb` structures **or** a single FASTA file of sequences. A FASTA input runs the sequence model only: `--model` and `--ids_file` are ignored, and `--threshold` uses only its first value. **(required)** |
| `-o`, `--output_dir` | Folder for results (default: `<repo>/results`). |
| `-f`, `--ids_file` | Text file listing structures to run, one per line. Each entry is an id, optionally with a `.cif` / `.pdb` extension and/or a relative subfolder path (`abCD`, `abCD.cif`, `sub/abCD`, `sub1/sub2/abCD.cif`), resolved under the input folder. An id without an extension resolves to `.cif` if present, else `.pdb`. Default: all *top-level* files in the input folder. |
| `-a`, `--aspect` | Comma-separated GO aspects (ontologies) to run: any of `MF`, `CC`, `BP` (case-insensitive). Default: `mf,cc,bp`. |
| `-m`, `--model` | Which model to run: `sequence` (embeddings only), `structure` (distograms only) or `fusion` (both). Only the needed inputs are computed and outputs carry only that model's columns. Default: `fusion`. |
| `-b`, `--batch_size` | Proteins per inference batch (default: `32`). |
| `-t`, `--threshold` | Keep a GO term in the summary if **any** model (sequence, structure, fusion) scores ≥ threshold. Either one float applied to all models (`0.1`) or two comma-separated floats applied to fusion/sequence and structure respectively (`0.1,0.2`). The structural prober is trained with a different loss and outputs higher probabilities on average, hence the higher default for it. `0` (or `0,0`) keeps everything; `1` (or `1,1`) keeps nothing (default: `0.1,0.2`). |
| `-k`, `--top_k` | Maximum GO terms per protein in the summary (default: all selected). |
| `-p`, `--prop` | Propagate scores up the GO hierarchy. Adds the `preds_propagated/` folder and the propagated columns to the summary (default: off). |
| `-s`, `--summary` | Write only `prediction_summary.csv`, skipping the `preds/` (and `preds_propagated/`) folders (default: off). With `--prop`, the summary still includes the propagated columns. |
| `-v`, `--verbose` | Enable debug logging (default: off). |

### Example 

Run a subset of structures with a stricter (global) thresholds:

```bash
python src/deepFRI2/deepfri2.py -i structures/ -o results/run1 -f ids.txt -t 0.3
```

### Notes

- GPU environment is the default and recommended one.
- The model runs in float32. GO ranking and thresholded term sets are effectively identical across CPU/GPU. Differences in probabilities are of order  $\mathcal{O}(10^{-7})$ between GPUs (the same CUDA versions) and $\mathcal{O}(10^{-6})$ between GPU and CPU.
- In the current setup, the model processes up to 1,020 aa. Longer proteins are truncated during inference (no functional signal beyond 1,020 aa), but ESM embeddings are generated for the full protein, which may be time-consuming. Therefore, it is recommended to run the model on functionally relevant domains. There is no lower limit; however, the structural prober is not sensitive to proteins shorter than 60 aa (in which case predictions equal the mean across the training data).
- The current version was trained on gapless structures, so **fully resolved inputs (no missing residues) are recommended**. For structures with gaps, a missing residue zeroes out its whole row/column in the residue–residue similarity map, breaking the backbone-adjacency band and pushing the structure model out of distribution. As a rough safeguard we fill only the immediate `-1/+1` off-diagonals at gap positions with `1` (a non-zero, "these consecutive residues are neighbours" signal). 
  
## Output

Predictions are written under the output folder for ontologies selected by the `--aspect` argument (MF, CC, BP by default):

- `prediction_summary.csv` — top predicted GO terms per protein, with raw scores for the fusion, structure, and sequence models (and GO-hierarchy-propagated scores when `--prop` is set).
- `preds/<protein>__<ontology>.csv` — full per-term probabilities (fusion / structure / sequence + gate). Omitted when `--summary` is set.
- `preds_propagated/<protein>__<ontology>.csv` — full per-term probabilities after GO-hierarchy propagation (only when `--prop` is set; omitted when `--summary` is set).
- `log.txt` — the run log.

For a quick overview of predicted functions, please take a look at the `pred_prob` (raw probabilities) column in `prediction_summary.csv` — or, when you run with `--prop`, the `pred_prop_prob` column (consistent probabilities i.e., the more general the term, the higher its probability). In some cases, it is also useful to check purely structure- and sequence-based outputs (see `struct_prob`, `seq_prob` etc.). For a downstream analysis, you may wish to check the full output in `preds` (and, with `--prop`, `preds_propagated`) folders.

## Interpretability

Similarly to deepFRI, deepFRI2 allows for residue-level identification of functionally relevant residues. For a given protein–GO term pair, the model produces a report with sequence- and structure-based analyses. Importantly, it also provides GO term-specific calibration curves to help users assess the reliability of the functional prediction and, in turn, how much to trust the identified residues.

### Generating the report

Reports are generated through a separate entry point that first predicts protein function and then explains the predictions. It requires structures, since the structural part is computed from coordinates. To explain specific protein and GO term pairs, list them in a CSV or TSV with `protein_id` and `go_term` columns:

```bash
python src/deepFRI2/interpret.py -i structures/ -o results/reports --go_terms pairs.tsv
```

Without `--go_terms`, every term scoring at least the first `--threshold` value is explained, up to `--max_terms` per protein and aspect (default 11); if none passes, the best `--top_k_fallback` terms are used. All `deepfri2.py` flags apply here as well, and known reference residues can be passed with `--true_residues` to be drawn on the plots for comparison.

Explanations always come from the fusion model, weighted by its own gate, so a term decided on sequence grounds is explained mostly by sequence signals and a structure-driven term by structural ones.

### Output

One folder per protein and GO term, `<output_dir>/<protein>/<GO_id>/`:

- `sequence_analysis.png` — the per-residue report.
- `structure_analysis.html` — a self-contained interactive 3D viewer.
- `activity_site_candidates.csv` — contiguous candidate sites, ranked and labelled `AS1`, `AS2`, ...
- `residues.csv` / `top_residues.csv` — every attribution signal per residue.
- `top_kernel_windows.csv` — the distogram windows that drove the structural branch.
- `summary.json` — headline numbers and file paths.

`interpretability_summary.csv` holds one row per analyzed pair.

### Reading the report

#### Residue-level view

In `sequence_analysis.png` the figure header gives the fusion, sequence and structure probabilities and the gate. The panels:

- **Confidence estimation** — precision and recall at every threshold for this particular term, on the evaluation and test splits, since a score of 0.4 can be strong evidence for a rare term and weak for a common one. Shown only when a calibration file is present under `params/<ontology>/`.
- **Sequence signal** — per-residue attribution of the sequence branch, with the pooling attention (sharp, residue-specific peaks).
- **Structure signal** — the left panel shows the structural similarity map in its lower triangle and the residue–residue attribution in its upper triangle, so a contact that mattered can be read against the contact that exists. The right panel shows which windows the kernels responded to.
- **Combined signal** — the gate merges the two branch signals into the combined influence (bars), from which the activity score (line) is derived. The merge is multiplicative, so both drop wherever either branch provides little or no signal.

![Sequence analysis](sequence_analysis.png)

#### 3D structure view

`structure_analysis.html` is self-contained and opens in any browser. It shows the structure alongside a per-residue sequence track and a side panel with three controls:

- **Colour residues by** selects the signal painted on both the structure and the track: `Sequence local`, `Structure local (all)`, `Structure local (top)` or `Activity score` (default). Values are normalized from 0 (inactive) to 1 (most active), and the panel states what each signal measures. Comparing the sequence and structure colourings shows whether the two branches agree on a site.
- **Pinned residues** collects residues clicked on the ribbon, on an atom or in the sequence track, and lists their attribution values for this GO term. `Clear` empties the list.
- **Activity-site candidates** lists the `AS` segments of `activity_site_candidates.csv`, each with a `Focus` button that centres the view on it.

![Structure analysis](structure_analysis.png)

## Runtime

End-to-end runtime, excluding model loading at startup (which typically takes a couple of seconds per run), depends primarily on the available computational resources and protein length. Initial benchmarks using the default batch size of 32 yielded the following throughput:

|  | GPU (NVIDIA A100) | CPU server (48 cores) | Laptop (Apple M3 Pro, 11 cores) |
|---|:---:|:---:|:---:|
| Fusion | 0.2–0.3 | 0.6–1.3 |  33 |
| Sequence | 0.1–0.2 |  0.4–1.0 |  2.3–6.2 |

These measurements, with the exception of the laptop benchmark for the fusion model (where a dataset with shorter proteins was used), were obtained on protein datasets with median sequence lengths ranging from 150 to 440 amino acids.

For large-scale inference, we recommend using a GPU or a multi-core CPU server. On CPU, ESM embeddings are computed one sequence at a time, with each forward pass utilizing all available cores.

The model can also be run on a personal computer, such as a laptop. The structure model is considerably slower on Apple Silicon because the PyTorch CPU build does not use MKL. Local CPU inference is therefore best suited for small runs (e.g., by selecting a subset of `.cif`/`.pdb` files with `--ids_file`) or for sequence-only inference. In the latter case, most of the computation time is spent generating embeddings (approximately 97–99%), while the actual model inference is very fast.

## Troubleshooting

If you run into installation problems, find a bug, or would like to propose an improvement, please raise an issue or write directly to p.szczerbiak[at]sanoscience.org.
