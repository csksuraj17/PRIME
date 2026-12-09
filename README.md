# PRIME · AAAI-27
**Diagnose, Restore, and Reassess Modality Reliability for Robust Multimodal Intent Recognition**

PRIME estimates the reliability of text, audio and video, restores modality representations using complementary sources, and reassesses their reliability before fusion. The model is in `prime_model.py`. Training and evaluation share one entry point, `train.py`.

## Prepare the data

Place the original split files and precomputed Qwen2.5-Omni features under a common data directory. Each split TSV needs an `id` and a `label` column. Each feature pickle maps a string sample ID to a token sequence of shape `[length, dimension]` or a single feature vector.

| Dataset directory | Split files | Feature files |
|---|---|---|
| `MIntRec/` | `train1.tsv`, `dev1.tsv`, `test1.tsv` | `tokens_text.pkl`, `tokens_audio.pkl`, `tokens_video.pkl` |
| `MIntRec2.0/` | Same split filenames | `embeddings_out_2/text_embeddings.pkl`, `embeddings_out_2/audio_embeddings.pkl`, `embeddings_out_2/video_embeddings.pkl` |

The default feature dimension is 3584. Override it per modality with `--in_dim_t`, `--in_dim_a` and `--in_dim_v`.

## Train

Install PyTorch for your platform, then run from the repository root:

```bash
python -m pip install -r requirements.txt
export DATA_ROOT=/path/to/Dataset
SEED=1 bash scripts/train_mintrec.sh
SEED=1 bash scripts/train_mintrec2.sh
```

Both examples restore all three modalities using per-source conditioning. The router uses predictive confidence (`conf`), epistemic disagreement (`epi`), divergence from cross-modal consensus (`rel`), and embedding magnitude (`mag`). Use `--diag_families` to select a subset for ablations.

## Results

By default, checkpoints, logs and CSVs go under `PRIME_MIntRec/` or `PRIME_MIntRec2/` in the working directory. Use separate output locations for different configurations. For five-seed results, run seeds 1–5 and average each metric over one row per seed. Multiply by 100 for percentages. P, R and F1 use the macro columns. WF1 uses `f1_weighted`.

## Additional evaluations

| Experiment | Flags |
|---|---|
| Missing modality and different-label conflict | `--robustness_extra true` |
| Corruption severity versus estimated weakness | `--reliability_eval true` |
| Gaussian-noise training and transfer to masking | `--train_corruption_family noise --cross_corruption_eval true --heldout_corruption_family mask` |

Use `--eval_checkpoint PATH` with the matching architecture and diagnostic order to evaluate a saved checkpoint. The standard noise sweep perturbs input features before projection. The cross-corruption evaluation perturbs projected features. See `python train.py --help` for options.

## Reproducibility

The launch scripts are examples. Exact training commands and dependency versions for the reported runs have not been verified. The release requires separately prepared features and splits. It does not include the feature extractor, trained checkpoints, or dedicated pre/post-weight and precision-zeroing evaluations.
