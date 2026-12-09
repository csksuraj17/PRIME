"""Train and evaluate PRIME on precomputed text, audio and video features."""
from pathlib import Path
import os, csv, time, math, pickle, argparse
from collections import Counter
from datetime import datetime
import numpy as np
import pandas as pd
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, RandomSampler
from torch.nn.utils.rnn import pad_sequence
from torch.optim import AdamW
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, classification_report
from transformers import get_linear_schedule_with_warmup
from tqdm import tqdm


from prime_model import (
    PRIMEClassifier, FocalLoss, build_loss_weights, LOSS_KEYS,
    corrupt_tokens, energy_score, js_divergence,
)


def set_seed(s):
    torch.manual_seed(s); torch.cuda.manual_seed_all(s)
    np.random.seed(s)
    import random; random.seed(s)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def str2bool(v):
    return v if isinstance(v, bool) else str(v).lower() in ("1", "true", "t", "yes", "y")


# ============================================================================
# data
# ============================================================================
class PRIMEDataset(Dataset):
    def __init__(self, tsv, args, path, le):
        self.df = pd.read_csv(path / tsv, sep="\t")
        self.df["y"] = le.transform(self.df["label"].astype(str))
        with open(path / args.text_pkl, "rb") as f: self.text = pickle.load(f)
        with open(path / args.audio_pkl, "rb") as f: self.audio = pickle.load(f)
        with open(path / args.video_pkl, "rb") as f: self.video = pickle.load(f)

    def __len__(self): return len(self.df)

    def _t(self, x):
        return torch.as_tensor(x).float() if not isinstance(x, torch.Tensor) else x.float()
    
    def __getitem__(self, i):
        r = self.df.iloc[i]
        idv = str(r["id"])

        t = self._t(self.text[idv])
        a = self._t(self.audio[idv])
        v = self._t(self.video[idv])

        if t.dim() == 1:
            t = t.unsqueeze(0)
        if a.dim() == 1:
            a = a.unsqueeze(0)
        if v.dim() > 2:
            v = v.squeeze(1)
        if v.dim() == 1:
            v = v.unsqueeze(0)

        return {
            "id": idv,
            "label_text": str(r["label"]),   # original label
            "y": torch.tensor(int(r["y"])),
            "t": t,
            "a": a,
            "v": v
        }

    
def collate(batch):
    def pm(ts):
        p = pad_sequence(ts, batch_first=True, padding_value=0.0)
        m = torch.zeros(p.shape[:2])
        for i, x in enumerate(ts):
            m[i, :x.size(0)] = 1.0
        return p, m

    out = {
        "labels": torch.stack([b["y"] for b in batch]),
        "ids": [b["id"] for b in batch],
        "label_texts": [b["label_text"] for b in batch],
    }

    for m in ["t", "a", "v"]:
        p, mask = pm([b[m] for b in batch])
        key = {"t": "text", "a": "audio", "v": "video"}[m]
        out[key] = {"tokens": p, "mask": mask}

    return out

# ============================================================================
# train / eval
# ============================================================================
def evaluate(model, loader, device, mode="val", corrupt_modality=None, corrupt_sev=0.0):
    """If corrupt_modality is set, inject that severity of corruption at test time."""
    model.eval()
    preds, gts = [], []
    with torch.no_grad():
        for batch in loader:
            if corrupt_modality is not None and corrupt_sev > 0:
                key = {"a": "audio", "v": "video", "t": "text"}[corrupt_modality]
                tk = batch[key]["tokens"]; mk = batch[key]["mask"]
                sev = torch.full((tk.size(0),), corrupt_sev)
                batch[key]["tokens"] = corrupt_tokens(tk, mk, sev, "noise")
            logits, _, _ = model(batch, labels=None, corrupt=False, return_losses=False)
            preds.extend(logits.argmax(1).cpu().numpy())
            gts.extend(batch["labels"].numpy())
    acc = accuracy_score(gts, preds)
    f1 = f1_score(gts, preds, average="weighted")
    if mode == "test":
        return acc, f1, precision_score(gts, preds, average="weighted"), \
            recall_score(gts, preds, average="weighted"), \
            classification_report(gts, preds, output_dict=True, zero_division=0)
    return acc, f1


# ============================================================================
# robustness: complete missing modality and label-conflict
# ============================================================================
class LabelConflictDataset(Dataset):
    """Replace one modality using a deterministic DIFFERENT-LABEL test donor.

    The original sample's ID and intent label are retained. The donor supplies
    the complete sequence and its actual length; collate() pads as usual.
    This is a controlled label-inconsistent swap.
    """
    def __init__(self, dataset, modality, seed):
        import random
        self.dataset = dataset
        self.modality = modality
        labels = dataset.df["y"].to_numpy()
        rng = random.Random(seed)
        by_label = {}
        for i, label in enumerate(labels):
            by_label.setdefault(int(label), []).append(i)
        if len(by_label) < 2:
            raise ValueError("Conflict evaluation needs at least two intent labels")
        self.donors = []
        for i, label in enumerate(labels):
            # Uniform over eligible donor samples, deterministic across loaders.
            eligible = [j for other, group in by_label.items()
                        if other != int(label) for j in group]
            self.donors.append(rng.choice(eligible))

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, i):
        sample = self.dataset[i].copy()
        donor = self.dataset[self.donors[i]]
        sample[self.modality] = donor[self.modality].clone()
        return sample


@torch.no_grad()
def evaluate_missing_modality(model, loader, modality):
    """Set all feature vectors for one modality to zero; KEEP valid masks.

    Keeping masks avoids undefined all-masked attention pooling and represents
    complete loss of modality information, not removal of the model's branch.
    """
    model.eval()
    key = {"t": "text", "a": "audio", "v": "video"}[modality]
    predictions, labels = [], []
    for batch in loader:
        batch[key]["tokens"] = torch.zeros_like(batch[key]["tokens"])
        logits, _, _ = model(batch, labels=None, corrupt=False, return_losses=False)
        predictions.extend(logits.argmax(1).cpu().tolist())
        labels.extend(batch["labels"].tolist())
    return accuracy_score(labels, predictions), f1_score(labels, predictions, average="weighted", zero_division=0)


def evaluate_extra_robustness(model, original_loader, dataset, seed, csv_path,
                              dataset_name, study, tag, logger):
    """Run missing and label-mismatched conflict for every PRESENT modality.

    Writes an independent long-format CSV to avoid corrupting the header of
    existing results.csv files that contain only Gaussian-noise columns.
    """
    records = []
    clean_acc, clean_f1 = evaluate(model, original_loader, next(model.parameters()).device)
    records.append(dict(condition="clean", modality="none", accuracy=clean_acc,
                        f1_weighted=clean_f1))
    for mod in model.present:
        missing_acc, missing_f1 = evaluate_missing_modality(model, original_loader, mod)
        records.append(dict(condition="missing_zero_features", modality=mod,
                            accuracy=missing_acc, f1_weighted=missing_f1))
        logger.info(f"EXTRA robustness: missing {mod}: acc={missing_acc:.4f} WF1={missing_f1:.4f}")

        conflict_dataset = LabelConflictDataset(dataset, mod, seed)
        conflict_loader = DataLoader(conflict_dataset, batch_size=original_loader.batch_size,
                                     shuffle=False, collate_fn=collate, num_workers=0)
        conflict_acc, conflict_f1 = evaluate(model, conflict_loader,
                                             next(model.parameters()).device)
        records.append(dict(condition="different_label_conflict", modality=mod,
                            accuracy=conflict_acc, f1_weighted=conflict_f1))
        logger.info(f"EXTRA robustness: conflicting {mod}: acc={conflict_acc:.4f} WF1={conflict_f1:.4f}")

    parent = os.path.dirname(os.path.abspath(csv_path))
    os.makedirs(parent, exist_ok=True)
    columns = ["study", "tag", "seed", "dataset", "condition", "modality",
               "accuracy", "f1_weighted", "timestamp"]
    new_csv = not os.path.exists(csv_path) or os.path.getsize(csv_path) == 0
    if not new_csv:
        with open(csv_path, newline="") as f:
            existing_header = next(csv.reader(f))
        if existing_header != columns:
            raise ValueError(f"Incompatible CSV header in {csv_path}; use a new --robustness_extra_csv path")
    stamp = f"{datetime.now():%Y%m%d_%H%M%S}"
    with open(csv_path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        if new_csv:
            writer.writeheader()
        for result in records:
            writer.writerow(dict(study=study, tag=tag, seed=seed,
                                 dataset=dataset_name, timestamp=stamp,
                                 **result))
    logger.info(f"Extra robustness results saved: {csv_path}")
    return records



# ============================================================================
# projected-space cross-corruption
# generalization and severity/reliability alignment.
# ============================================================================
@torch.no_grad()
def evaluate_corruption_family(model, loader, modality, kind, severity, seed,
                               record_reliability=False):
    """
    Fixed RNG makes the condition reproducible. The intervention is made AFTER
    model projection, matching the supervised corruption used during training.
    """
    model.eval()
    # Fork RNG so evaluation does not change global training randomness.
    devices = list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
    ys, ps, weaknesses, pre_errors, post_errors, pre_weaknesses, post_weaknesses = [], [], [], [], [], [], []
    with torch.random.fork_rng(devices=devices):
        set_seed(seed)
        for batch in loader:
            logits, w, _ = model(batch, labels=None, corrupt=False, return_losses=False,
                                 eval_corruption={"modality": modality, "kind": kind,
                                                  "severity": severity},
                                 record_rebuttal=record_reliability)
            ps.extend(logits.argmax(-1).cpu().tolist())
            ys.extend(batch["labels"].tolist())
            if record_reliability:
                mi = model.present.index(modality)
                tr = model._last_rebuttal_trace
                weaknesses.extend(w[:, mi].cpu().tolist())
                pre_weaknesses.extend(tr["weakness_pre"][:, mi].cpu().tolist())
                post_weaknesses.extend(tr["weakness_post"][:, mi].cpu().tolist())
                pre_errors.extend(tr["error_pre"][modality].cpu().tolist())
                post_errors.extend(tr["error_post"][modality].cpu().tolist())
    return {
        "accuracy": accuracy_score(ys, ps),
        "f1_weighted": f1_score(ys, ps, average="weighted", zero_division=0),
        "weakness": weaknesses, "weakness_pre": pre_weaknesses,
        "weakness_post": post_weaknesses,
        "error_pre": pre_errors, "error_post": post_errors,
    }


def evaluate_cross_and_reliability(model, loader, args, logger, csv_path):
    """Evaluate train-family vs held-out family and direct weakness alignment.

    A genuine held-out-family claim REQUIRES a checkpoint trained with a single
    family, not mixed. In addition, each modality is evaluated independently.
    """
    from scipy.stats import spearmanr
    seen = args.train_corruption_family
    if args.cross_corruption_eval and seen == "mixed":
        raise ValueError("Cross-family generalization requires a SINGLE-FAMILY training "
                         "checkpoint (--train_corruption_family noise/mask/shuffle). "
                         "Use --reliability_eval true for an existing mixed checkpoint.")
    unseen = args.heldout_corruption_family
    if args.cross_corruption_eval and unseen == seen:
        raise ValueError("Held-out family must differ from training corruption family")
    families = ((seen, unseen) if args.cross_corruption_eval else
                (args.reliability_test_family,))
    severities = [float(x) for x in args.rebuttal_severities.split(",")]
    if any(x < 0 or x > 1 for x in severities) or len(set(severities)) < 2:
        raise ValueError("--rebuttal_severities must have >=2 distinct values in [0,1]")
    records = []
    for mod in model.present:
        for family in families:
            per_condition = []
            for sev in severities:
                result = evaluate_corruption_family(model, loader, mod, family, sev,
                                                     args.seed + 1907, True)
                rec = {"study": args.study, "tag": args.tag, "seed": args.seed,
                       "dataset": args.dataset, "train_family": seen,
                       "test_family": family,
                       "seen": ("mixed_train" if seen == "mixed" else int(family == seen)),
                       "modality": mod, "severity": sev,
                       "accuracy": result["accuracy"],
                       "f1_weighted": result["f1_weighted"],
                       "weakness_pre_mean": float(np.mean(result["weakness_pre"])),
                       "weakness_post_mean": float(np.mean(result["weakness_post"])),
                       "embedding_error_pre_mean": float(np.mean(result["error_pre"])),
                       "embedding_error_post_mean": float(np.mean(result["error_post"])),
                       "timestamp": f"{datetime.now():%Y%m%d_%H%M%S}"}
                per_condition.append((sev, result, rec))
                records.append(rec)
                logger.info(f"CROSS-REBUTTAL {mod} {family} {sev}: acc={rec['accuracy']:.4f} "
                            f"wf1={rec['f1_weighted']:.4f} weakness={rec['weakness_pre_mean']:.4f}")
            # Per-sample pooled Spearman across all severity levels.
            x, y = [], []
            for sev, result, _ in per_condition:
                x.extend([sev] * len(result["weakness_pre"]))
                y.extend(result["weakness_pre"])
            rho, pval = spearmanr(x, y)
            for _, _, rec in per_condition:
                rec["severity_weakness_spearman"] = float(rho)
                rec["spearman_p"] = float(pval)
    os.makedirs(os.path.dirname(os.path.abspath(csv_path)), exist_ok=True)
    cols = list(records[0].keys())
    # Separate CSV and check schema before appending seed results.
    new_csv = not os.path.exists(csv_path) or os.path.getsize(csv_path) == 0
    if not new_csv:
        with open(csv_path, newline="") as f:
            if next(csv.reader(f)) != cols:
                raise ValueError(f"Incompatible output header: {csv_path}")
    with open(csv_path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=cols)
        if new_csv:
            writer.writeheader()
        writer.writerows(records)
    logger.info(f"Cross-family + reliability results saved to {csv_path}")
    return records


@torch.no_grad()
def diagnostic_audit(model, loader, device, logger):
    """Correlate each diagnostic family with per-modality correctness. Negative/near-zero
    correlation => that family is not measuring weakness."""
    model.eval()
    fam = model.diag_families
    diag_vals = {m: {f: [] for f in fam} for m in model.present}
    correct = {m: [] for m in model.present}
    for batch in loader:
        dev = device
        toks = {m: batch[{"t": "text", "a": "audio", "v": "video"}[m]] for m in model.present}
        H = {}
        for m in model.present:
            tk = model.proj[m](toks[m]["tokens"].to(dev))
            H[m] = model._pool(tk, toks[m]["mask"].to(dev), m)
        Z, EPI, P, cons = model._aux_outputs(H)
        y = batch["labels"].to(dev)
        for m in model.present:
            d = model._diagnostics(H[m], Z[m], EPI[m], P[m], cons, m)   # [B,Dd]
            for j, f in enumerate(fam):
                diag_vals[m][f].extend(d[:, j].cpu().tolist())
            correct[m].extend((Z[m].argmax(1) == y).float().cpu().tolist())
    logger.info("==== DIAGNOSTIC AUDIT (corr with per-modality ERROR; want >0) ====")
    for m in model.present:
        err = 1 - np.array(correct[m])
        for f in fam:
            x = np.array(diag_vals[m][f])
            c = np.corrcoef(x, err)[0, 1] if x.std() > 1e-6 else 0.0
            logger.info(f"   modality {m} | {f:5s} corr(error) = {c:+.3f}")


def train(args, model, device, le, logger):
    path = Path(args.dataset_path) / args.dataset
    tr = PRIMEDataset(args.train_file_path, args, path, le)
    va = PRIMEDataset(args.val_file_path, args, path, le)
    trl = DataLoader(tr, sampler=RandomSampler(tr), batch_size=args.train_batch_size,
                     collate_fn=collate, num_workers=0)
    val = DataLoader(va, batch_size=args.test_batch_size, collate_fn=collate, num_workers=0)
    model.to(device)

    nod = ["bias", "LayerNorm.weight", "LayerNorm.bias", "diag_norm", "mod_emb"]
    groups = [
        {"params": [p for n, p in model.named_parameters() if p.requires_grad and not any(k in n for k in nod)],
         "weight_decay": args.weight_decay},
        {"params": [p for n, p in model.named_parameters() if p.requires_grad and any(k in n for k in nod)],
         "weight_decay": 0.0},
    ]
    opt = AdamW(groups, lr=args.learning_rate, eps=1e-8)
    total = max(1, len(trl)) * args.num_train_epochs
    sched = get_linear_schedule_with_warmup(opt, int(args.warmup_proportion * total), total)

    cw = None
    if args.use_class_weights:
        cnt = Counter(tr.df["y"]); freq = torch.tensor([cnt.get(c, 0) for c in range(model.num_classes)], dtype=torch.float)
        cw = (freq.sum() / (freq.clamp(min=1) * model.num_classes)).to(device)
    crit = FocalLoss(args.focal_gamma, cw, args.label_smoothing) if args.loss_type == "focal" \
        else nn.CrossEntropyLoss(weight=cw, label_smoothing=args.label_smoothing)

    lw = build_loss_weights(args)
    history = {k: [] for k in ["total", "cls"] + LOSS_KEYS}
    best_f1, patience = 0.0, 0

    for ep in range(args.num_train_epochs):
        model.train()
        pbar = tqdm(trl, desc=f"epoch {ep+1}/{args.num_train_epochs}", leave=False)
        for batch in pbar:
            y = batch["labels"].to(device)
            logits, w, losses = model(batch, labels=y, corrupt=True)
            L_cls = crit(logits, y)
            total_loss = lw["cls"] * L_cls + sum(lw[k] * losses[k] for k in LOSS_KEYS)
            history["total"].append(total_loss.item()); history["cls"].append(L_cls.item())
            for k in LOSS_KEYS: history[k].append(losses[k].item())
            opt.zero_grad(); total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
            opt.step(); sched.step()
            pbar.set_postfix(loss=f"{total_loss.item():.3f}", cls=f"{L_cls.item():.3f}")

        acc, f1 = evaluate(model, val, device, "val")
        logger.info(f"epoch {ep+1} | val acc {acc:.4f} f1 {f1:.4f} | "
                    + ", ".join(f"{k}:{np.mean(history[k][-len(trl):]):.3f}" for k in LOSS_KEYS))

        print(f"epoch {ep+1} | val acc {acc:.4f} f1 {f1:.4f}")
        
        if f1 > best_f1:
            best_f1, patience = f1, 0
            torch.save({"model": model.state_dict()},
                       os.path.join(args.output_dir, f"prime_{args.modality}{args.seed}.pth"))
        else:
            patience += 1
        if patience >= args.patience:
            logger.info(f"early stop @ {ep+1}"); break

    # load best
    ckpt = os.path.join(args.output_dir, f"prime_{args.modality}{args.seed}.pth")
    if os.path.isfile(ckpt):
        model.load_state_dict(torch.load(ckpt, map_location=device)["model"])
    return model, history, val

@torch.no_grad()
def gate_report(model, loader, device, logger, corrupt_sev=0.0, corrupt_modality=None):
    if getattr(model, "blend", "convex") != "gated":
        return
    model.eval(); acc = {}
    for batch in loader:
        if corrupt_modality and corrupt_sev > 0:
            key = {"a":"audio","v":"video","t":"text"}[corrupt_modality]
            tk, mk = batch[key]["tokens"], batch[key]["mask"]
            batch[key]["tokens"] = corrupt_tokens(tk, mk,
                torch.full((tk.size(0),), corrupt_sev), "noise")
        model(batch, corrupt=False, return_losses=False)
        for m, g in model._last_gate.items():
            acc.setdefault(m, []).append(g.mean().item())
    for m, v in acc.items():
        logger.info(f"gate g_{m} @ corrupt({corrupt_modality},{corrupt_sev}) = {sum(v)/len(v):.3f}")
        

@torch.no_grad()
def profile_model(model, sample_batch, device, iters=30, warmup=5):
    """Return params, per-sample inference latency (ms), peak GPU memory (MB),
    and best-effort GFLOPs. FLOPs/memory degrade gracefully if tools/GPU absent."""
    model.eval()
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    bs = sample_batch["labels"].size(0)

    # ---- latency + peak memory ----
    def _fwd():
        model(sample_batch, labels=None, corrupt=False, return_losses=False)

    if device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(device)
    for _ in range(warmup):
        _fwd()
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(iters):
        _fwd()
    if device.type == "cuda":
        torch.cuda.synchronize()
    latency_ms = (time.time() - t0) / iters / max(1, bs) * 1000.0   # per-sample ms
    gpu_mem_mb = (torch.cuda.max_memory_allocated(device) / 1e6) if device.type == "cuda" else float("nan")

    # ---- FLOPs (best-effort; data-dependent branches make this approximate) ----
    gflops = float("nan")
    try:
        from fvcore.nn import FlopCountAnalysis

        class _Wrap(nn.Module):
            def __init__(self, m):
                super().__init__(); self.m = m
            def forward(self, batch):
                return self.m(batch, labels=None, corrupt=False, return_losses=False)[0]

        flops = FlopCountAnalysis(_Wrap(model), (sample_batch,))
        flops.unsupported_ops_warnings(False); flops.uncalled_modules_warnings(False)
        gflops = flops.total() / bs / 1e9        # per-sample GFLOPs
    except Exception:
        try:
            from thop import profile as thop_profile
            macs, _ = thop_profile(model, inputs=(sample_batch,), verbose=False)
            gflops = 2 * macs / bs / 1e9
        except Exception:
            pass   # leave as nan; report separately

    return {"total_params": total_params, "trainable_params": trainable_params,
            "latency_ms_per_sample": round(latency_ms, 4),
            "gpu_mem_mb": round(gpu_mem_mb, 2) if gpu_mem_mb == gpu_mem_mb else "NA",
            "gflops_per_sample": round(gflops, 4) if gflops == gflops else "NA"}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True, choices=["MIntRec", "MIntRec2.0"])
    p.add_argument("--dataset_path", default="../Dataset/")

    p.add_argument("--train_file_path", default=None)
    p.add_argument("--val_file_path", default=None)
    p.add_argument("--test_file_path", default=None)

    p.add_argument("--text_pkl", default=None)
    p.add_argument("--audio_pkl", default=None)
    p.add_argument("--video_pkl", default=None)
    p.add_argument("--output_dir", default=None)
    p.add_argument("--results_csv", default=None)

    p.add_argument("--in_dim", default=3584, type=int)        # shared default
    p.add_argument("--in_dim_t", default=None, type=int)      # per-modality overrides
    p.add_argument("--in_dim_a", default=None, type=int)
    p.add_argument("--in_dim_v", default=None, type=int)
    p.add_argument("--embed_dim", default=256, type=int)
    p.add_argument("--num_train_epochs", default=200, type=int)
    p.add_argument("--train_batch_size", default=64, type=int)
    p.add_argument("--test_batch_size", default=32, type=int)
    p.add_argument("--patience", default=5, type=int)
    p.add_argument("--learning_rate", default=3e-4, type=float)
    p.add_argument("--weight_decay", default=0.01, type=float)
    p.add_argument("--warmup_proportion", default=0.2, type=float)
    p.add_argument("--max_grad_norm", default=1.0, type=float)
    p.add_argument("--label_smoothing", default=0.05, type=float)
    p.add_argument("--seed", default=42, type=int)
    p.add_argument("--modality", default="ta_v_")

    # ---- architecture toggles (ablation surface) ----
    p.add_argument("--diag_families", default="conf,epi,rel,mag")   # comma list
    p.add_argument("--contextual_router", default=True, type=str2bool)
    p.add_argument("--pool", default="attn", choices=["attn", "mean"])
    p.add_argument("--protos_per_class", default=4, type=int)
    p.add_argument("--variational", default=True, type=str2bool)
    p.add_argument("--probe_k", default=5, type=int)
    p.add_argument("--fusion", default="precision", choices=["precision", "learned", "uniform"])
    p.add_argument("--corrupt_prob", default=0.4, type=float)
    p.add_argument("--depth", default=2, type=int)
    
    # ---- supervision toggles ----
    p.add_argument("--use_het", default=True, type=str2bool)
    p.add_argument("--use_severity", default=True, type=str2bool)
    p.add_argument("--use_restore", default=True, type=str2bool)
    p.add_argument("--use_gen_cls", default=True, type=str2bool)
    p.add_argument("--use_kl", default=True, type=str2bool)
    p.add_argument("--use_proto_t", default=True, type=str2bool)
    p.add_argument("--use_pcls_t", default=True, type=str2bool)
    p.add_argument("--use_class_weights", default=True, type=str2bool)
    p.add_argument("--loss_type", default="ce", choices=["ce", "focal"])
    p.add_argument("--focal_gamma", default=2.0, type=float)
    p.add_argument("--gen_cond", default="concat", choices=["concat", "per_source"])
    p.add_argument("--blend", default="convex", choices=["convex", "gated"])

    # ---- loss weights ----
    p.add_argument("--w_cls", default=1.0, type=float)
    p.add_argument("--w_het", default=0.3, type=float)
    p.add_argument("--w_sev", default=0.5, type=float)
    p.add_argument("--w_restore", default=0.5, type=float)
    p.add_argument("--w_gen_cls", default=0.3, type=float)
    p.add_argument("--w_kl", default=0.01, type=float)
    p.add_argument("--w_proto", default=0.05, type=float)
    p.add_argument("--w_pcls", default=0.1, type=float)

    
    p.add_argument("--audit", default=True, type=str2bool)
    p.add_argument("--robustness", default=True, type=str2bool)
    p.add_argument("--robustness_extra", default=False, type=str2bool,
                   help="Evaluate missing modality and different-label cross-modal conflict")
    p.add_argument("--robustness_extra_csv", default=None,
                   help="Separate results CSV for missing/conflict evaluations")
    p.add_argument("--train_corruption_family", default="mixed",
                   choices=["mixed", "noise", "mask", "shuffle"],
                   help="Training corruption family; mixed retains original behavior")
    p.add_argument("--cross_corruption_eval", default=False, type=str2bool,
                   help="Run train-family vs held-out-family evaluation and reliability analysis")
    p.add_argument("--reliability_eval", default=False, type=str2bool,
                   help="Run severity-vs-weakness analysis on any checkpoint, including mixed")
    p.add_argument("--reliability_test_family", default="noise",
                   choices=["noise", "mask", "shuffle"],
                   help="Corruption family for standalone reliability evaluation")
    p.add_argument("--heldout_corruption_family", default="mask",
                   choices=["noise", "mask", "shuffle"])
    p.add_argument("--rebuttal_severities", default="0.0,0.25,0.5,0.75,1.0")
    p.add_argument("--cross_corruption_csv", default=None)
    p.add_argument("--eval_checkpoint", default=None,
                   help="Skip training and evaluate an existing matching PRIME checkpoint")
    p.add_argument("--study", default="single", type=str)   # which ablation study this run belongs to
    p.add_argument("--tag", default="full", type=str)        # the specific config tag within the study
    p.add_argument("--profile", default=True, type=str2bool) # measure params/latency/flops/memory
    args = p.parse_args()

    # ---- dataset-dependent defaults (resolved AFTER parsing) ----
    if args.dataset == "MIntRec":
        file_name = "PRIME_MIntRec"
        d_text, d_audio, d_video = "tokens_text.pkl", "tokens_audio.pkl", "tokens_video.pkl"
        train_file_path, val_file_path,test_file_path = "train1.tsv", "dev1.tsv", "test1.tsv"

    elif args.dataset == "MIntRec2.0":
        file_name = "PRIME_MIntRec2"
        d_text  = "embeddings_out_2/text_embeddings.pkl"
        d_audio = "embeddings_out_2/audio_embeddings.pkl"
        d_video = "embeddings_out_2/video_embeddings.pkl"
        train_file_path, val_file_path, test_file_path = "train1.tsv", "dev1.tsv", "test1.tsv"
    else:
        raise ValueError(f"unknown dataset {args.dataset}")

    args.text_pkl    = args.text_pkl    or d_text
    args.audio_pkl   = args.audio_pkl   or d_audio
    args.video_pkl   = args.video_pkl   or d_video

    args.train_file_path = args.train_file_path or train_file_path
    args.val_file_path = args.val_file_path or val_file_path
    args.test_file_path = args.test_file_path or test_file_path
    
    args.output_dir  = args.output_dir  or f"./{file_name}/ckpt/"
    args.results_csv = args.results_csv or f"{file_name}/results.csv"
    args.log_dir     = f"{file_name}/logs"

    set_seed(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(args.log_dir, exist_ok=True)
    import logging
    logging.basicConfig(filename=f"{args.log_dir}/prime_{datetime.now():%Y%m%d_%H%M%S}.log",
                        level=logging.INFO, format="%(asctime)s %(message)s")
    logger = logging.getLogger("prime"); logger.setLevel(logging.INFO)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    path = Path(args.dataset_path) / args.dataset
    df = pd.read_csv(path / args.train_file_path, sep="\t")
    le = LabelEncoder(); le.fit(df["label"].astype(str))

    cfg = dict(
        num_classes=len(le.classes_), embed_dim=args.embed_dim,
        in_dims={"t": args.in_dim_t or args.in_dim,
                 "a": args.in_dim_a or args.in_dim,
                 "v": args.in_dim_v or args.in_dim},
        modality=args.modality, pool=args.pool,
        diag_families=[x for x in args.diag_families.split(",") if x],
        contextual_router=args.contextual_router,
        protos_per_class=args.protos_per_class, variational=args.variational,
        probe_k=args.probe_k, fusion=args.fusion, corrupt_prob=args.corrupt_prob,
        use_het=args.use_het, use_severity=args.use_severity,
        use_restore=args.use_restore, use_gen_cls=args.use_gen_cls,
        use_kl=args.use_kl,use_proto_t=args.use_proto_t,use_pcls_t=args.use_pcls_t,
        gen_cond=args.gen_cond,
        blend=args.blend,depth=args.depth,
        train_corruption_family=args.train_corruption_family
    )
    model = PRIMEClassifier(cfg)
    logger.info(f"params: {sum(p.numel() for p in model.parameters()):,}")

    if args.eval_checkpoint:
        model.to(device)
        checkpoint = torch.load(args.eval_checkpoint, map_location=device, weights_only=True)
        state = checkpoint.get("model", checkpoint)
        # Older four-probe checkpoints can include unused class-statistics buffers.
        state = {key: value for key, value in state.items() if not key.startswith("stats.")}
        model.load_state_dict(state, strict=True)
        logger.info(f"Loaded checkpoint for evaluation: {args.eval_checkpoint}")
    else:
        t0 = time.time()
        model, history, _ = train(args, model, device, le, logger)
        logger.info(f"train time {time.time()-t0:.0f}s")

    te = PRIMEDataset(args.test_file_path, args, path, le)
    tel = DataLoader(te, batch_size=args.test_batch_size, collate_fn=collate, num_workers=0)
    acc, f1, prec, rec, report = evaluate(model, tel, device, "test")
    logger.info(f"TEST acc {acc:.4f} f1 {f1:.4f} p {prec:.4f} r {rec:.4f}")

    # full metric breakdown from the classification report (macro + weighted)
    macro, weighted = report["macro avg"], report["weighted avg"]
    metrics = {
        "accuracy": round(acc, 6),
        "precision_macro": round(macro["precision"], 6),
        "recall_macro": round(macro["recall"], 6),
        "f1_macro": round(macro["f1-score"], 6),
        "precision_weighted": round(weighted["precision"], 6),
        "recall_weighted": round(weighted["recall"], 6),
        "f1_weighted": round(weighted["f1-score"], 6),
    }

    if args.audit:
        diagnostic_audit(model, tel, device, logger)

    robustness = {f"rob_{m}_sev{s}": "NA"
                  for m in ["a", "v"] for s in [0.0, 0.25, 0.5, 0.75, 1.0]}
    if args.robustness:
        logger.info("==== ROBUSTNESS (test-time corruption) ====")
        for mod in [m for m in model.present if m in model.enhanced]:
            for sev in [0.0, 0.25, 0.5, 0.75, 1.0]:
                a, _ = evaluate(model, tel, device, "val", corrupt_modality=mod, corrupt_sev=sev)
                robustness[f"rob_{mod}_sev{sev}"] = round(a, 6)
                logger.info(f"   corrupt {mod} @ {sev:.2f} -> acc {a:.4f}")

    if args.cross_corruption_eval or args.reliability_eval:
        cross_csv = (args.cross_corruption_csv or
                     os.path.join(file_name, "cross_corruption_reliability.csv"))
        evaluate_cross_and_reliability(model, tel, args, logger, cross_csv)

    if args.robustness_extra:
        extra_csv = (args.robustness_extra_csv or
                     os.path.join(file_name, "robustness_missing_conflict.csv"))
        evaluate_extra_robustness(model, tel, te, args.seed, extra_csv,
                                  args.dataset, args.study, args.tag, logger)

    # ---- cost / complexity profiling ----
    prof = {"total_params": sum(p.numel() for p in model.parameters()),
            "trainable_params": sum(p.numel() for p in model.parameters() if p.requires_grad),
            "latency_ms_per_sample": "NA", "gpu_mem_mb": "NA", "gflops_per_sample": "NA"}
    if args.profile:
        try:
            sample = next(iter(tel))
            prof = profile_model(model, sample, device)
            logger.info(f"PROFILE params(tr)={prof['trainable_params']:,} "
                        f"latency={prof['latency_ms_per_sample']}ms/samp "
                        f"gpu={prof['gpu_mem_mb']}MB gflops={prof['gflops_per_sample']}")
        except Exception as e:
            logger.info(f"profiling failed: {e}")

    # ---- assemble one fully-descriptive result row ----
    Path(args.results_csv).parent.mkdir(parents=True, exist_ok=True)
    empty = not os.path.isfile(args.results_csv) or os.stat(args.results_csv).st_size == 0
    row = {
        # provenance / which ablation this run belongs to
        "study": args.study, "tag": args.tag, "seed": args.seed, "dataset": args.dataset,
        # architecture / config knobs (one column per ablation axis)
        "modality": args.modality, "diag_families": args.diag_families,
        "contextual_router": args.contextual_router, "fusion": args.fusion,
        "use_het": args.use_het, "use_severity": args.use_severity, "use_restore": args.use_restore,
        "use_gen_cls": args.use_gen_cls, "corrupt_prob": args.corrupt_prob,
        "protos_per_class": args.protos_per_class, "probe_k": args.probe_k,
        "pool": args.pool, "loss_type": args.loss_type, "learning_rate": args.learning_rate,
        # full evaluation metrics
        **metrics,
        # cost / complexity
        "total_params": prof["total_params"], "trainable_params": prof["trainable_params"],
        "latency_ms_per_sample": prof["latency_ms_per_sample"],
        "gflops_per_sample": prof["gflops_per_sample"], "gpu_mem_mb": prof["gpu_mem_mb"],
        # robustness sweep + timestamp
        **robustness, "timestamp": f"{datetime.now():%Y%m%d_%H%M%S}",
        
    }
    with open(args.results_csv, "a", newline="") as f:
        wcsv = csv.DictWriter(f, fieldnames=list(row.keys()))
        if empty:
            wcsv.writeheader()
        wcsv.writerow(row)
    print(f"[{args.study}/{args.tag}] acc {acc:.4f} f1 {f1:.4f} -> {args.results_csv}")


if __name__ == "__main__":
    main()