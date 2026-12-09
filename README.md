# PRIME · AAAI-27
**Diagnose, Restore, and Reassess Modality Reliability for Robust Multimodal Intent Recognition**

PRIME estimates the reliability of text, audio and video features for each example. It selects restoration sources, constructs residual updates and reassesses the features before fusion.

## Files
- `train.py` loads precomputed features, trains the model, selects a validation checkpoint and reports test metrics.
- `prime_model.py` contains the contextual router, prototype memory, residual generator, fusion and loss functions. The classifier is `PRIMEClassifier`.
- `scripts/` contains example commands for each dataset.

## Environment
Install PyTorch for your platform, then run `python -m pip install -r requirements.txt`. The dependency list names the imports used by the scripts. Exact versions from the original experiments were unavailable. Optional FLOP accounting uses fvcore or thop. Run `python train.py --help` for the full argument list.

## Input data
Supply precomputed Qwen2.5-Omni features and the original train/dev/test splits. Each TSV must have a header with at least `id` and `label`. Each pickle is a dictionary keyed by the string form of the same sample ID. A typical value is a token sequence of shape [sequence length, feature dimension]. A single feature vector is treated as one token. The loader pads each modality separately. The default input dimension is 3584; set `--in_dim_t`, `--in_dim_a` and `--in_dim_v` to match the supplied features.

| Directory under DATA_ROOT | Split files | Feature files |
|---|---|---|
| MIntRec/ | train1.tsv, dev1.tsv, test1.tsv | tokens_text.pkl, tokens_audio.pkl, tokens_video.pkl |
| MIntRec2.0/ | train1.tsv, dev1.tsv, test1.tsv | embeddings_out_2/text_embeddings.pkl, embeddings_out_2/audio_embeddings.pkl, embeddings_out_2/video_embeddings.pkl |

## Reliability diagnostics
The four inputs to the reliability router are predictive confidence (energy, `conf`), epistemic disagreement (`epi`), divergence from cross-modal consensus (`rel`), and embedding magnitude (`mag`). Select subsets with `--diag_families` for ablations. Prototype memory supports restoration. Older four-input checkpoints require matching architecture and diagnostic order; five-input router weights have incompatible dimensions.

## Training
From the repository root:
```bash
export DATA_ROOT=/path/to/Dataset
SEED=1 bash scripts/train_mintrec.sh
SEED=1 bash scripts/train_mintrec2.sh
```
These are launch examples. They select restoration for all three modalities, four diagnostic families, and per-source conditioning. Under per-source conditioning each source is compared with its own batch-median precision. The original CLI defaults are also available through train.py. Check the complete settings against the experiment logs before treating a command as the exact paper configuration.

Checkpoints, logs and results are written relative to the current working directory, under PRIME_MIntRec/ or PRIME_MIntRec2/. Use a separate working directory per configuration to keep checkpoints from different experiments distinct. For a five-seed study, run the same configuration once per seed (1 through 5), then average each metric over the five distinct rows. The CSV stores fractions; multiply the mean by 100 to report percentages. The paper's P, R and F1 use the macro columns; WF1 uses f1_weighted.

## Supplementary evaluations
Run `python train.py --help` for options. The driver supports missing-feature and different-label conflict tests (`--robustness_extra true`), weakness-versus-severity evaluation (`--reliability_eval true`) and cross-corruption evaluation (`--cross_corruption_eval true`). For noise-only training and transfer to masking, specify `--train_corruption_family noise --heldout_corruption_family mask`. To evaluate a saved model use `--eval_checkpoint PATH` with matching architecture and data arguments. The standard noise sweep perturbs input tokens; the cross-corruption analysis applies perturbations after feature projection. Record the evaluation flags alongside each result.
