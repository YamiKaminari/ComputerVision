# Group Activity Recognition from Player Tracking

Re-implementation of the tracking baseline of *"Pixels or Positions? Benchmarking Modalities in Group Activity Recognition"* (Karki et al., 2025) on SoccerNet-GAR, a failure analysis of that baseline, and a more robust version of it.

Course project, Computer Vision, Fall 2026, FAST-NUCES.
Authors: [group members' names and roll numbers]

## What this repository contains

| Part | What it does |
|---|---|
| **Baseline** | Re-implements the paper's best tracking model (graph network over 22 players and the ball, max-pooled over 16 frames) and runs 22 stress tests on it. |
| **Improved system** | Trains on deliberately damaged clips and adds tracking-quality inputs. Compares four models and picks one using validation data only. |
| **Extra evaluation** | Tests all models on 34 further matches that were never used for training or validation, with a bootstrap over matches. |

### Summary of results

| | Baseline | Improved (`aug_qf`) | Paper (full data, 5 seeds) |
|---|---|---|---|
| Official test, balanced accuracy | 76.0 | 71.2 | 77.8 |
| Official test, macro F1 | 56.9 | 57.7 | 57.0 |
| 44 unseen matches, macro F1 | 56.7 | 58.6 | not reported |
| 44 unseen matches, accuracy | 78.1 | 80.5 | not reported |

Balanced accuracy on the official test under damage (baseline to improved):

| Failure case | Baseline | Improved |
|---|---|---|
| Ball missing | 47.9 | 57.9 |
| 8 players missing | 53.5 | 75.0 |
| 4 frames kept | 50.7 | 63.4 |
| 30% of role labels wrong | 51.3 | 71.8 |
| 60% of role labels wrong | 20.2 | 63.4 |
| First 4 frames only | 11.0 | 41.1 |
| Clean data | 76.0 | 71.2 |

Across 44 unseen matches, the improved model gains 1.9 points of macro F1 (95% interval +1.1 to +2.8) and 2.4 points of accuracy (+2.0 to +2.7). Its balanced accuracy is 1.7 points lower (interval -3.4 to +0.1), and GOAL recall falls from 0.55 to 0.37. See the limitations below.

## Important notes on scope

- This is a **re-implementation**, not the authors' code. We used the hyper-parameters from the authors' published configuration file. No source code from their repository was copied.
- Details we could not confirm are our own assumptions. The main one is the "positional" edge definition: we connect each node to its 8 nearest neighbours within 15 m. We also added residual connections, layer normalisation and mean aggregation, because the plain 20-layer version did not learn.
- We trained on a **subset** (16 matches) with **one seed** per model. Compare with the paper's numbers as a reference only.
- The model-selection rule was revised after we had seen test-set stress results. The revised rule uses validation data only. The report describes this.
- The video model of the paper was not reproduced.

## Repository layout

```
.
├── baseline/
│   └── gar_baseline.ipynb          data download and conversion, baseline, stress tests
├── improved/
│   └── gar_improved.ipynb          variants (aug, qf, aug_qf), selection, comparison
├── evaluation/
│   └── gar_extra_matches.ipynb     34 extra held-out matches, bootstrap, stress tests
├── results/                        result tables (CSV) and figures (PNG) produced by the notebooks
├── docs/
│   ├── report.pdf
│   └── slides.pptx
└── README.md
```

The notebooks keep their data, weights and results on Google Drive. The folders are created automatically:

```
MyDrive/
├── sngar_cache/            converted arrays (train.npz, valid.npz, test.npz)
├── sngar_cache_extra/      converted arrays of the extra matches
├── sngar_subset.tar        backup of the raw clips of the subset
├── gar_ckpt/               model weights, one folder per model (best.pt, last.pt, history.csv)
└── gar_results/            baseline/, improved/, extra_matches/: tables and figures
```

## Data

The data is **not included**. SoccerNet-GAR (tracking branch) is a gated dataset on Hugging Face (`OpenSportsLab/SoccerNet-GAR`) under an access agreement.

1. Create a Hugging Face account and request access to the dataset. Wait for approval and sign the agreement.
2. Create a read access token and keep it secret. Never paste it into a notebook or a message.

Subset used (shard numbers in the `tracking` branch):

| Role | Shards | Clips | Matches |
|---|---|---|---|
| Training | train 0, 4, 5, 9 | 20,000 | 16 |
| Validation | valid 0 | 5,000 | 4 |
| Official test | test 0, 1, 2 | 13,689 | 10 |
| Extra held-out matches | train 1, 2, 3, 6, 7, 8, 10, 11, 12 and valid 1, 2, minus every match seen in training or validation | 47,240 | 34 |

The ten classes are PASS, PLAYER SUCCESSFUL TACKLE, OUT, HEADER, THROW IN, CROSS, FREE KICK, SHOT, GOAL and HIGH PASS. The data is strongly imbalanced (PASS is 64% of the training clips, GOAL 0.3%, HIGH PASS 0.1%).

## Installation

The notebooks are written for **Google Colab**. No local installation is needed.

1. Open a notebook in Colab (Runtime, Change runtime type, **T4 GPU**).
2. In the left sidebar, open the key icon (Secrets), add a secret named `HF_TOKEN` with your token, and enable notebook access for that notebook.
3. Run the cells from top to bottom. Every download or conversion step skips itself if its result already exists, first on the local disk and then on Drive.

Libraries used: PyTorch, NumPy, pandas, scikit-learn, matplotlib, tqdm, `huggingface_hub` and `hf_xet`. Colab already has all of them except the upgraded Hugging Face packages, which the first cells install:

```
pip install -U huggingface_hub hf_xet
```

If Colab asks you to restart the session after this, restart once and continue without running the install cell again.

The notebooks also run outside Colab, with local folders instead of Google Drive. We tested this only on synthetic data on a CPU, and the model cells of the baseline notebook only on Colab.

## How to run

### 1. Baseline (`baseline/gar_baseline.ipynb`)

1. Set `QUICK_TEST = True` for a 3-epoch check, then `False` for the full run.
2. Run all cells. The notebook downloads the shards, converts the clips, trains the baseline, evaluates it once on the test set, runs the 22 stress tests and the data-quality analysis.
3. Training takes about 10 minutes on a T4 (16 epochs of about 37 seconds each, early stopping).

Expected output (single seed, so small differences are normal): validation balanced accuracy of about 0.70, and on the test set about 76.0% balanced accuracy, 56.9% macro F1 and 77.5% accuracy. The model has 175,774 parameters.

### 2. Improved system (`improved/gar_improved.ipynb`)

Needs the cache and the baseline weights from step 1.

1. Run all cells. It trains the variants listed in `TRAIN_VARIANTS` (`aug`, `qf`, `aug_qf`), about 17 to 31 minutes each on a T4.
2. It loads the baseline from its saved weights and evaluates all models with identical code and identical damage.
3. The final model is chosen on the validation set under stress.

Expected output: a clean-data table, per-class tables, the stress tables for all models, a headline table (baseline against improved), pitch examples of clips the baseline gets wrong and the improved model gets right, and a per-match table.

### 3. Extra held-out matches (`evaluation/gar_extra_matches.ipynb`)

1. Run all cells. It downloads the unused shards, removes every clip from a match seen in training or validation, converts the rest and tests all models.
2. Do not switch the Colab runtime between the download and the line that confirms that the extra cache was backed up to Drive. Switching restarts the session and deletes the raw clips.

Expected output: clean results on the extra matches and on all 44 matches, per-class results, the bootstrap table, per-match results and stress tests on the extra matches.

## Evaluation protocol

- **Metrics:** balanced accuracy (average recall over the 10 classes), macro F1 and accuracy.
- **Stress tests** damage only the test clips and use a fixed seed, so every model gets identical damage: position noise (0.5 to 4 m), noise on estimated positions only, players missing (2, 4, 8), ball missing, frames kept (4, 2, 1), first or last 4 frames only, wrong roles (10%, 30%, 60%), mirrored pitch (x, y).
- **Model selection** uses validation data only. The test set is evaluated once per model.
- **Confidence intervals** come from resampling whole matches 1,000 times. They cover the choice of matches, not the randomness of training.
- **Seeds:** training 42, stress tests 0, bootstrap 0.

## Pretrained weights

The weights are about the size of a few hundred kilobytes each and are stored in `gar_ckpt/<model>/best.pt` on Drive. The model code is in the notebooks, and the class and role order is saved with the weights in `model_meta.json` when you run the export cell. Check with your instructor whether weights trained on the gated data may be shared before adding them to this repository.

## Limitations

- Training used 16 matches and one seed per model. Differences of about one point should be treated as noise.
- The edge definition and some other details are assumptions (see above).
- The extra matches come from the same tournament and tracking provider, so they are not a test on a different dataset.
- Stress tests use random damage. Real tracking errors are correlated across players and time.
- Recall for GOAL is clearly lower in the improved model, and rare classes remain hard for both models.
- The quality-aware inputs did not help on the worst-tracked clips.
- The official test set has only 12 HIGH PASS and 30 GOAL clips, so its balanced accuracy is noisy.

## Acknowledgements and references

- D. Karki, M. Ramazanova, A. Cioppa, S. Giancola, B. Ghanem, *Pixels or Positions? Benchmarking Modalities in Group Activity Recognition*, arXiv:2511.12606, 2025.
- Authors' code and configuration files: https://github.com/drishyakarki/pixels_vs_positions (configuration values only).
- Dataset: OpenSportsLab, SoccerNet-GAR, https://huggingface.co/datasets/OpenSportsLab/SoccerNet-GAR (gated access).

```bibtex
@article{karki2025pixels,
  title={Pixels or Positions? Benchmarking Modalities in Group Activity Recognition},
  author={Karki, Drishya and Ramazanova, Merey and Cioppa, Anthony and Giancola, Silvio and Ghanem, Bernard},
  journal={arXiv preprint arXiv:2511.12606},
  year={2025}
}
```

## Licence

[Add a licence for your own code. The data is not covered by it and remains under its access agreement.]
