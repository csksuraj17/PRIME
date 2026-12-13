import sys
import random
import os
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Dict, List
import pickle


import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from transformers import (
    Qwen2_5OmniThinkerForConditionalGeneration,
    Qwen2_5OmniProcessor,
    BitsAndBytesConfig,
    Trainer,
    TrainingArguments,
    EarlyStoppingCallback,
)
from peft import (
    LoraConfig,
    PeftModel,
    get_peft_model,
    prepare_model_for_kbit_training,
    TaskType,
)
from qwen_omni_utils import process_mm_info
import warnings
warnings.filterwarnings("ignore", category=FutureWarning)

# --------------------------------------------------------------------------- #
# Config
# --------------------------------------------------------------------------- #
MODEL_ID    = "Qwen/Qwen2.5-Omni-7B"
HIDDEN_SIZE = 3584
EMBED_DIM   = 1024          # == HIDDEN_SIZE to skip the projection
POOLING     = "last"        # "last" (recommended for a causal LM) or "mean"
TEMPERATURE = 0.07
ALIGN_W     = 0.05          # light regularizer only -- NOT primary objective
SUPCON_W    = 0.1           # light regularizer only -- NOT primary objective
CLS_W       = 1.0           # PRIMARY objective: fused tri-modal classification (this ships)
CLS_MODAL_W = 0.2           # secondary: per-modality classification, reported but not primary
DETACH_MODAL_HEADS = True   # if True, per-modality heads train on detached embeddings
                             # so their loss can NEVER pull the shared backbone away
                             # from what's best for the fused (primary) classifier
USE_PK_SAMPLER = False      # PKSampler forces class-balanced batches -- needed when
                             # SUPCON_W was the primary objective; with SUPCON_W now a
                             # light regularizer, a standard shuffled sampler is more
                             # appropriate for a classification-primary objective
ATTN_IMPL   = "sdpa"        # "flash_attention_2" if flash-attn is installed
OUTPUT_DIR  = "./qwen-omni-embed-qlora_mm"

# ---- sequence-length caps: THE memory levers (bound tokens per item) -------
FPS              = 1        # frames/sec sampled from the video
VIDEO_MAX_FRAMES = 16       # HARD cap on frames per clip (independent of length)
VIDEO_MAX_PIXELS = 200704   # per-frame pixel cap (=256*28*28)
AUDIO_MAX_SEC    = 30       # truncate audio track to this many seconds
AUDIO_SR         = 16000    # Qwen audio sample rate

EARLY_STOPPING_PATIENCE  = 3
EARLY_STOPPING_THRESHOLD = 0.0

TRAIN_TSV, VAL_TSV, TEST_TSV = "train1.tsv", "dev1.tsv", "test1.tsv"

BATCH = 4
P_CLASSES, K_PER_CLASS = 8, 2   # used when SUPCON_W > 0; batch becomes P*K

# Video decoding is not fork-safe; 0 = decode in main process. >0 uses "spawn".
NUM_WORKERS = 0


# --------------------------------------------------------------------------- #
# Numerically-safe L2 normalization
# --------------------------------------------------------------------------- #
def safe_normalize(x, dim=-1, eps=1e-8):
    # Clamp the argument of sqrt (not just the divisor like F.normalize does),
    # so the backward pass stays finite even for a (near-)zero vector.
    return x / (x.pow(2).sum(dim, keepdim=True) + eps).sqrt()


# --------------------------------------------------------------------------- #
# Conversation builders (one modality each)
# --------------------------------------------------------------------------- #
def conv_text(text):
    return [{"role": "user", "content": [{"type": "text", "text": text}]}]

def conv_video(path):
    return [{"role": "user", "content": [{
        "type": "video", "video": path,
        "fps": FPS, "max_frames": VIDEO_MAX_FRAMES, "max_pixels": VIDEO_MAX_PIXELS,
    }]}]

def conv_audio(arr):
    return [{"role": "user", "content": [{"type": "audio", "audio": arr}]}]


def clip_audio(arr):
    arr = np.asarray(arr, dtype=np.float32)
    if arr.size == 0 or not np.isfinite(arr).all() or np.abs(arr).max() < 1e-6:
        arr = np.zeros(AUDIO_SR // 10, dtype=np.float32)  # 0.1s silence placeholder
    n = AUDIO_MAX_SEC * AUDIO_SR
    return arr[:n] if len(arr) > n else arr


# --------------------------------------------------------------------------- #
# Dataset
# --------------------------------------------------------------------------- #
def build_label_map(train_tsv):
    labels = pd.read_csv(train_tsv, sep="\t")["label"].astype(str).unique()
    return {lab: i for i, lab in enumerate(sorted(labels))}


class TsvDataset(torch.utils.data.Dataset):
    def __init__(self, tsv_path, label2id):
        self.df = pd.read_csv(tsv_path, sep="\t").reset_index(drop=True)
        self.labels = [label2id[str(l)] for l in self.df["label"]]

    def __len__(self): return len(self.df)

    def __getitem__(self, i):
        row = self.df.iloc[i]
        return {
            "id": str(row["id"]),
            "text": str(row["text"]),
            "video_path": str(row["video_path"]),
            "label_id": self.labels[i],
        }


@dataclass
class MultiViewCollator:
    """Builds three batched, single-modality input dicts + labels."""
    processor: Any

    def _build(self, convs, audios=None):
        text = self.processor.apply_chat_template(
            convs, add_generation_prompt=False, tokenize=False)
        a, i, v = process_mm_info(convs, use_audio_in_video=False)
        if audios is not None:
            a = audios
        return self.processor(text=text, audio=a, images=i, videos=v,
                              return_tensors="pt", padding=True,
                              use_audio_in_video=False, fps=FPS)

    def __call__(self, batch):
        texts  = [b["text"] for b in batch]
        vpaths = [b["video_path"] for b in batch]

        audio_arrays = []
        for p in vpaths:
            au, _, _ = process_mm_info([conv_video(p)], use_audio_in_video=True)
            audio_arrays.append(clip_audio(au[0]))

        return {
            "text":  self._build([conv_text(t)  for t in texts]),
            "video": self._build([conv_video(p) for p in vpaths]),
            "audio": self._build([conv_audio(a) for a in audio_arrays],
                                  audios=audio_arrays),
            "labels": torch.tensor([b["label_id"] for b in batch], dtype=torch.long),
        }


class PKSampler(torch.utils.data.Sampler):
    def __init__(self, labels, p, k):
        self.by_class = defaultdict(list)
        for idx, lab in enumerate(labels):
            self.by_class[lab].append(idx)
        self.classes = list(self.by_class)
        self.p, self.k = p, k
        self.num_batches = max(1, len(labels) // (p * k))

    def __iter__(self):
        for _ in range(self.num_batches):
            for c in random.sample(self.classes, min(self.p, len(self.classes))):
                pool = self.by_class[c]
                yield from (random.sample(pool, self.k) if len(pool) >= self.k
                            else random.choices(pool, k=self.k))

    def __len__(self): return self.num_batches * self.p * self.k


# --------------------------------------------------------------------------- #
# Model
# --------------------------------------------------------------------------- #
def load_thinker(for_training):
    bnb = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
    model = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
        MODEL_ID, quantization_config=bnb, torch_dtype=torch.bfloat16,
        attn_implementation=ATTN_IMPL, device_map={"": 0})
    model.config.use_cache = False
    if for_training:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=False)
        lora = LoraConfig(
            r=16, lora_alpha=32, lora_dropout=0.05, bias="none",
            task_type=TaskType.FEATURE_EXTRACTION,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                            "gate_proj", "up_proj", "down_proj"])
        model = get_peft_model(model, lora)
        model.enable_input_require_grads()
        model.print_trainable_parameters()
    return model


class OmniEmbedder(nn.Module):
    def __init__(self, model, pooling=POOLING, hidden_size=HIDDEN_SIZE,
                 embed_dim=EMBED_DIM, temperature=TEMPERATURE, num_classes=20):
        super().__init__()
        self.model = model
        self.pooling = pooling
        self.temperature = temperature
        self.proj = (nn.Identity() if embed_dim == hidden_size
                     else nn.Linear(hidden_size, embed_dim, bias=False).to(torch.bfloat16))

        # Fused tri-modal classifier. Kept explicitly in fp32. Its input (an
        # L2-normalized concat of LLM hidden states) is dominated by a few
        # massive-activation dims, so a LayerNorm up front bounds the scale
        # before the linear layers.
        self.classifier = nn.Sequential(
            nn.LayerNorm(embed_dim * 3),
            nn.Linear(embed_dim * 3, embed_dim),
            nn.ReLU(),
            nn.Linear(embed_dim, num_classes)
        ).float()

        # Per-modality classifier heads (NEW). Same design pattern, but each
        # operates on a single modality's own (separately L2-normalized)
        # embedding rather than the fused concatenation.
        def make_head():
            return nn.Sequential(
                nn.LayerNorm(embed_dim),
                nn.Linear(embed_dim, embed_dim),
                nn.ReLU(),
                nn.Linear(embed_dim, num_classes)
            ).float()

        self.classifier_text  = make_head()
        self.classifier_video = make_head()
        self.classifier_audio = make_head()

    def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs=None):
        self.model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs=gradient_checkpointing_kwargs)

    def gradient_checkpointing_disable(self):
        self.model.gradient_checkpointing_disable()

    def enable_input_require_grads(self):
        self.model.enable_input_require_grads()

    def encode(self, inputs, return_tokens=False):
        try:
            out = self.model(**inputs, output_hidden_states=True,
                             return_dict=True, logits_to_keep=1)
        except TypeError:
            out = self.model(**inputs, output_hidden_states=True, return_dict=True)
        h = out.hidden_states[-1]
        mask = inputs["attention_mask"]
        if self.pooling == "mean":
            m = mask.unsqueeze(-1).to(h.dtype)
            emb = (h * m).sum(1) / m.sum(1).clamp(min=1e-6)
        else:
            last = mask.sum(1) - 1
            emb = h[torch.arange(h.size(0), device=h.device), last]
        pooled = self.proj(emb)
        if return_tokens:
            # h: [batch, seq_len, hidden_size] -- last-layer per-token hidden
            # states, BEFORE pooling and BEFORE proj. proj is only applied to
            # the pooled vector above; per-token states are returned in their
            # raw hidden_size dimensionality (3584), not embed_dim (1024),
            # since proj was trained/defined for the pooled vector only.
            return pooled, h, mask
        return pooled

    @staticmethod
    def _clip(a, b, tau):
        a = safe_normalize(a.float(), dim=-1)
        b = safe_normalize(b.float(), dim=-1)
        logits = a @ b.t() / tau
        tgt = torch.arange(a.size(0), device=a.device)
        return 0.5 * (F.cross_entropy(logits, tgt) + F.cross_entropy(logits.t(), tgt))

    @staticmethod
    def _supcon(z, labels, tau):
        z = safe_normalize(z.float(), dim=-1)
        sim = z @ z.t() / tau
        sim = sim - sim.max(dim=1, keepdim=True).values.detach()
        B = z.size(0)
        self_mask = torch.eye(B, dtype=torch.bool, device=z.device)
        labels = labels.view(-1, 1)
        pos = (labels == labels.t()) & ~self_mask
        exp_sim = torch.exp(sim).masked_fill(self_mask, 0.0)
        log_prob = sim - torch.log(exp_sim.sum(1, keepdim=True) + 1e-12)
        counts = pos.sum(1)
        valid = counts > 0
        if not valid.any():
            return z.sum() * 0.0
        per = -(log_prob * pos).sum(1)[valid] / counts[valid].clamp(min=1)
        return per.mean()

    def forward(self, text, video, audio, labels):
        zt, zv, za = self.encode(text), self.encode(video), self.encode(audio)
        # Everything classifier-related runs in fp32 with autocast off. In
        # bf16 the eps inside safe_normalize is rounded away (bf16 eps ~=
        # 8e-3 >> 1e-8), so normalizing here MUST be done in fp32 to stay
        # gradient-safe.
        with torch.autocast(device_type="cuda", enabled=False):
            zf = safe_normalize(
                torch.cat([zt.float(), zv.float(), za.float()], dim=-1),
                dim=-1
            )
            logits = self.classifier(zf)
            cls_loss = F.cross_entropy(logits, labels)

            # Per-modality classification: each modality normalized on its
            # own (NOT jointly with the others), fed to its own head.
            # When DETACH_MODAL_HEADS is True, these heads train as pure
            # probes -- their gradient updates classifier_text/video/audio
            # ONLY, and can never influence the shared backbone/proj. This
            # guarantees the per-modality numbers are an honest read of
            # "what's already in this representation" without risk of
            # those heads steering the encoder away from what's best for
            # the fused (primary) classifier.
            zt_n = safe_normalize(zt.float(), dim=-1)
            zv_n = safe_normalize(zv.float(), dim=-1)
            za_n = safe_normalize(za.float(), dim=-1)

            zt_in = zt_n.detach() if DETACH_MODAL_HEADS else zt_n
            zv_in = zv_n.detach() if DETACH_MODAL_HEADS else zv_n
            za_in = za_n.detach() if DETACH_MODAL_HEADS else za_n

            logits_t = self.classifier_text(zt_in)
            logits_v = self.classifier_video(zv_in)
            logits_a = self.classifier_audio(za_in)

            cls_loss_t = F.cross_entropy(logits_t, labels)
            cls_loss_v = F.cross_entropy(logits_v, labels)
            cls_loss_a = F.cross_entropy(logits_a, labels)
            cls_loss_modal = (cls_loss_t + cls_loss_v + cls_loss_a) / 3.0

        tau = self.temperature
        align = (self._clip(zt, zv, tau) + self._clip(zt, za, tau)
                 + self._clip(zv, za, tau)) / 3.0
        Z = torch.cat([zt, zv, za], 0)
        Y = labels.repeat(3)
        supcon_loss = self._supcon(Z, Y, tau)

        loss = (
            ALIGN_W * align
            + SUPCON_W * supcon_loss
            + CLS_W * cls_loss
            + CLS_MODAL_W * cls_loss_modal
        )

        if not torch.isfinite(loss):
            with torch.no_grad():
                def _norm(z):
                    return z.float().norm(dim=-1)
                clf_w_finite = all(
                    torch.isfinite(p).all().item()
                    for p in self.classifier.parameters())
                print(
                    "[non-finite loss] "
                    f"align={align.item() if torch.isfinite(align).all() else 'nan'} "
                    f"supcon={supcon_loss.item() if torch.isfinite(supcon_loss).all() else 'nan'} "
                    f"cls={cls_loss.item() if torch.isfinite(cls_loss).all() else 'nan'} "
                    f"cls_modal={cls_loss_modal.item() if torch.isfinite(cls_loss_modal).all() else 'nan'} "
                    f"(t={cls_loss_t.item():.4f} v={cls_loss_v.item():.4f} a={cls_loss_a.item():.4f})\n"
                    f"  |zt|={_norm(zt).tolist()}\n"
                    f"  |zv|={_norm(zv).tolist()}\n"
                    f"  |za|={_norm(za).tolist()}\n"
                    f"  logits_finite={torch.isfinite(logits).all().item()} "
                    f"classifier_weights_finite={clf_w_finite}\n"
                    f"  labels={labels.tolist()} "
                    f"num_classes={self.classifier[-1].out_features}",
                    flush=True,
                )
            loss = 0.0 * (zt.float().sum() + zv.float().sum() + za.float().sum())
        return {"loss": loss, "fused_logits": logits.detach(), "labels": labels.detach()}


# --------------------------------------------------------------------------- #
# Trainer
# --------------------------------------------------------------------------- #
class EmbedTrainer(Trainer):
    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        out = model(text=inputs["text"], video=inputs["video"],
                    audio=inputs["audio"], labels=inputs["labels"])
        return (out["loss"], out) if return_outputs else out["loss"]

    def training_step(self, model, inputs, num_items_in_batch=None):
        # super() runs forward + backward; afterwards, scrub any non-finite
        # gradient to 0 so a single spiky batch can never write NaN/Inf into
        # a weight. Clipping alone can't do this (NaN * coef == NaN).
        loss = super().training_step(model, inputs, num_items_in_batch)
        for p in model.parameters():
            if p.grad is not None:
                torch.nan_to_num_(p.grad, nan=0.0, posinf=0.0, neginf=0.0)
        return loss

    def _get_train_sampler(self, *args, **kwargs):
        if USE_PK_SAMPLER:
            return PKSampler(self.train_dataset.labels, P_CLASSES, K_PER_CLASS)
        return super()._get_train_sampler(*args, **kwargs)

    def get_train_dataloader(self):
        return self._spawnify(super().get_train_dataloader())

    def get_eval_dataloader(self, eval_dataset=None):
        return self._spawnify(super().get_eval_dataloader(eval_dataset))

    def evaluation_loop(self, dataloader, description, prediction_loss_only=None,
                        ignore_keys=None, metric_key_prefix="eval"):
        """
        Overridden so eval reports FUSED classification accuracy/macro-F1
        (the primary deliverable per the stated deployment setup: always
        all 3 modalities available, fused result is what ships) rather than
        only the combined multi-term loss. These are computed manually here
        because the model's forward() doesn't match the (input_ids, labels)
        shape Trainer's default prediction_step/compute_metrics path expects.
        """
        model = self.model
        model.eval()

        total_loss = 0.0
        n_batches = 0
        all_logits, all_labels = [], []

        for inputs in dataloader:
            inputs = self._prepare_inputs(inputs)
            with torch.no_grad():
                out = model(text=inputs["text"], video=inputs["video"],
                            audio=inputs["audio"], labels=inputs["labels"])
            total_loss += float(out["loss"].item())
            n_batches += 1
            all_logits.append(out["fused_logits"].float().cpu())
            all_labels.append(out["labels"].cpu())

        logits = torch.cat(all_logits, dim=0).numpy()
        labels = torch.cat(all_labels, dim=0).numpy()
        preds = logits.argmax(axis=1)

        num_classes = logits.shape[1]
        accuracy = float((preds == labels).mean())
        macro_f1 = _macro_f1(labels, preds, num_classes)
        avg_loss = total_loss / max(n_batches, 1)

        metrics = {
            f"{metric_key_prefix}_loss": avg_loss,
            f"{metric_key_prefix}_accuracy": accuracy,
            f"{metric_key_prefix}_macro_f1": macro_f1,
        }
        print(f"\n[eval] loss={avg_loss:.4f}  accuracy={accuracy:.4f}  "
              f"macro_f1={macro_f1:.4f}  (N={len(labels)})", flush=True)

        from transformers.trainer_utils import EvalLoopOutput
        return EvalLoopOutput(predictions=logits, label_ids=labels,
                              metrics=metrics, num_samples=len(labels))

    @staticmethod
    def _spawnify(dl):
        if dl.num_workers and dl.multiprocessing_context is None:
            dl.multiprocessing_context = "spawn"
        return dl

    def _save(self, output_dir=None, state_dict=None):
        output_dir = output_dir or self.args.output_dir
        self.model.model.save_pretrained(output_dir)
        heads = {
            "classifier":       self.model.classifier.state_dict(),
            "classifier_text":  self.model.classifier_text.state_dict(),
            "classifier_video": self.model.classifier_video.state_dict(),
            "classifier_audio": self.model.classifier_audio.state_dict(),
        }
        if not isinstance(self.model.proj, nn.Identity):
            heads["proj"] = self.model.proj.state_dict()
        torch.save(heads, f"{output_dir}/embed_heads.pt")
        self.processing_class.save_pretrained(output_dir)

    def _load_best_model(self):
        best = self.state.best_model_checkpoint
        if best is None:
            return
        inner = self.model.model
        if isinstance(inner, PeftModel):
            inner.load_adapter(best, inner.active_adapter)
        head_path = os.path.join(best, "embed_heads.pt")
        if os.path.exists(head_path):
            sd = torch.load(head_path, map_location="cpu")
            if "proj" in sd and not isinstance(self.model.proj, nn.Identity):
                self.model.proj.load_state_dict(sd["proj"])
            if "classifier" in sd:
                self.model.classifier.load_state_dict(sd["classifier"])
            if "classifier_text" in sd:
                self.model.classifier_text.load_state_dict(sd["classifier_text"])
            if "classifier_video" in sd:
                self.model.classifier_video.load_state_dict(sd["classifier_video"])
            if "classifier_audio" in sd:
                self.model.classifier_audio.load_state_dict(sd["classifier_audio"])


# --------------------------------------------------------------------------- #
# Train (from zero)
# --------------------------------------------------------------------------- #
def train():
    label2id = build_label_map(TRAIN_TSV)
    processor = Qwen2_5OmniProcessor.from_pretrained(MODEL_ID)
    processor.tokenizer.padding_side = "right"
    embedder = OmniEmbedder(load_thinker(for_training=True),
                            num_classes=len(label2id))

    bs = (P_CLASSES * K_PER_CLASS) if USE_PK_SAMPLER else BATCH
    args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        per_device_train_batch_size=bs,
        per_device_eval_batch_size=bs,
        gradient_accumulation_steps=1,
        learning_rate=2e-5,
        num_train_epochs=30,
        warmup_ratio=0.1,
        lr_scheduler_type="cosine",
        bf16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        optim="paged_adamw_8bit",
        max_grad_norm=1.0,
        dataloader_num_workers=NUM_WORKERS,
        dataloader_persistent_workers=(NUM_WORKERS > 0),
        logging_steps=10,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="eval_accuracy",
        greater_is_better=True,
        save_total_limit=2,
        remove_unused_columns=False,
        label_names=["labels"],
        report_to="none",
    )
    trainer = EmbedTrainer(
        model=embedder, args=args,
        train_dataset=TsvDataset(TRAIN_TSV, label2id),
        eval_dataset=TsvDataset(VAL_TSV, label2id),
        data_collator=MultiViewCollator(processor),
        processing_class=processor,
        callbacks=[EarlyStoppingCallback(
            early_stopping_patience=EARLY_STOPPING_PATIENCE,
            early_stopping_threshold=EARLY_STOPPING_THRESHOLD)],
    )
    trainer.train()
    trainer.save_model(OUTPUT_DIR)
    np.save(f"{OUTPUT_DIR}/label2id.npy", label2id, allow_pickle=True)
    print(f"\nTraining complete. Saved to {OUTPUT_DIR}")


# --------------------------------------------------------------------------- #
# Load strictly from saved checkpoint, for test/inference
# --------------------------------------------------------------------------- #
def _load_label_map():
    """Prefer the label2id saved at train time; fall back to rebuilding it."""
    p = os.path.join(OUTPUT_DIR, "label2id.npy")
    if os.path.exists(p):
        return np.load(p, allow_pickle=True).item()
    return build_label_map(TRAIN_TSV)


def _load_for_inference():
    """
    Loads the base model + LoRA adapter + ALL classifier heads strictly from
    OUTPUT_DIR on disk. This is the only path the test/eval commands use --
    it never depends on any in-memory state from a training run, so you can
    run `train` and `test` as two fully separate process invocations.
    """
    processor = Qwen2_5OmniProcessor.from_pretrained(OUTPUT_DIR)
    processor.tokenizer.padding_side = "right"
    base = PeftModel.from_pretrained(load_thinker(for_training=False), OUTPUT_DIR)

    label2id = _load_label_map()
    embedder = OmniEmbedder(base, num_classes=len(label2id))

    heads_path = f"{OUTPUT_DIR}/embed_heads.pt"
    if not os.path.exists(heads_path):
        print(f"[WARN] {heads_path} not found -> classifier heads are RANDOM. "
              f"Classification metrics will be garbage.")
    else:
        extra = torch.load(heads_path, map_location="cpu")
        if "proj" in extra and not isinstance(embedder.proj, nn.Identity):
            embedder.proj.load_state_dict(extra["proj"])
        if "classifier" in extra:
            embedder.classifier.load_state_dict(extra["classifier"])
        if "classifier_text" in extra:
            embedder.classifier_text.load_state_dict(extra["classifier_text"])
        else:
            print("[WARN] classifier_text not found in checkpoint -> RANDOM weights")
        if "classifier_video" in extra:
            embedder.classifier_video.load_state_dict(extra["classifier_video"])
        else:
            print("[WARN] classifier_video not found in checkpoint -> RANDOM weights")
        if "classifier_audio" in extra:
            embedder.classifier_audio.load_state_dict(extra["classifier_audio"])
        else:
            print("[WARN] classifier_audio not found in checkpoint -> RANDOM weights")
    return embedder.eval().to("cuda"), processor


@torch.no_grad()
def _encode_raw(embedder, processor, modality, text=None, video_path=None):
    """
    Returns the RAW (un-normalized) pooled embedding. The fused
    classifier was trained on concat-THEN-normalize, and the per-modality
    heads were trained on each modality normalized on its own -- so we keep
    raw here and let callers normalize appropriately for whichever head
    they're feeding.
    """
    if modality == "text":
        convs, audios, ua = [conv_text(text)], None, False
    elif modality == "video":
        convs, audios, ua = [conv_video(video_path)], None, False
    elif modality == "audio":
        au, _, _ = process_mm_info([conv_video(video_path)], use_audio_in_video=True)
        au = [clip_audio(au[0])]
        convs, audios, ua = [conv_audio(au[0])], au, False
    else:
        raise ValueError(modality)

    t = processor.apply_chat_template(convs, add_generation_prompt=False, tokenize=False)
    a, i, v = process_mm_info(convs, use_audio_in_video=ua)
    if audios is not None:
        a = audios
    inputs = processor(text=t, audio=a, images=i, videos=v, return_tensors="pt",
                       padding=True, use_audio_in_video=ua, fps=FPS).to("cuda")
    return embedder.encode(inputs).float().cpu().numpy()[0]


@torch.no_grad()
def _encode_with_tokens(embedder, processor, modality, text=None, video_path=None):
    """
    Single-sample (batch size 1) encode that also returns the FULL per-token
    hidden states, pre-pooling, sliced down to the real (non-padded) length.

    Batch size is forced to 1 here specifically so there is no padding to
    worry about: with one sample, seq_len in the output IS the real length
    (the processor still left-pads/right-pads to some multiple internally
    for some modalities, so we still slice by the attention mask to be safe).

    Returns:
        pooled:  np.ndarray [embed_dim]      -- same as _encode_raw
        tokens:  np.ndarray [real_seq_len, hidden_size] -- per-token last-layer
                 hidden states, padding stripped, in fp32.
    """
    if modality == "text":
        convs, audios, ua = [conv_text(text)], None, False
    elif modality == "video":
        convs, audios, ua = [conv_video(video_path)], None, False
    elif modality == "audio":
        au, _, _ = process_mm_info([conv_video(video_path)], use_audio_in_video=True)
        au = [clip_audio(au[0])]
        convs, audios, ua = [conv_audio(au[0])], au, False
    else:
        raise ValueError(modality)

    t = processor.apply_chat_template(convs, add_generation_prompt=False, tokenize=False)
    a, i, v = process_mm_info(convs, use_audio_in_video=ua)
    if audios is not None:
        a = audios
    inputs = processor(text=t, audio=a, images=i, videos=v, return_tensors="pt",
                       padding=True, use_audio_in_video=ua, fps=FPS).to("cuda")

    pooled, h, mask = embedder.encode(inputs, return_tokens=True)

    # batch size is 1 here, so index [0]. Strip padding using the mask:
    # attention_mask is 1 for real tokens, 0 for padding. We assume
    # right-padding (processor.tokenizer.padding_side = "right" is set
    # everywhere in this script), so real tokens are a contiguous prefix.
    real_len = int(mask[0].sum().item())
    tokens = h[0, :real_len, :].float().cpu().numpy()   # [real_len, hidden_size]
    pooled_np = pooled.float().cpu().numpy()[0]          # [embed_dim]
    return pooled_np, tokens


@torch.no_grad()
def extract_embeddings_and_tokens(
    train_tsv,
    val_tsv,
    test_tsv,
    out_dir,
):
    """
    For every sample across train+val+test (ids assumed unique across all
    three, so split is not tracked), saves 6 pkl files:

      out_dir/
        pooled_text.pkl    -> {"ids": [...], "embed": [N, embed_dim] tensor}
        pooled_video.pkl   -> {"ids": [...], "embed": [N, embed_dim] tensor}
        pooled_audio.pkl   -> {"ids": [...], "embed": [N, embed_dim] tensor}
        tokens_text.pkl    -> {id: tensor[seq_len, hidden_size], ...}
        tokens_video.pkl   -> {id: tensor[seq_len, hidden_size], ...}
        tokens_audio.pkl   -> {id: tensor[seq_len, hidden_size], ...}

    Pooled embeddings are embed_dim (1024) -- after self.proj.
    Token embeddings are hidden_size (3584) -- last-layer, pre-pooling,
    pre-proj, padding already stripped per sample.

    NOTE: tokens_*.pkl files hold the FULL per-token hidden states for every
    sample in memory before writing to disk. With train+val+test combined
    and long video/audio sequences, this can be large -- confirm available
    RAM before running on the full dataset.
    """
    embedder, processor = _load_for_inference()
    os.makedirs(out_dir, exist_ok=True)

    all_ids, all_labels = [], []
    pooled = {"text": [], "video": [], "audio": []}
    tokens = {"text": {}, "video": {}, "audio": {}}

    datasets = [("train", train_tsv), ("val", val_tsv), ("test", test_tsv)]

    seen_ids = set()
    for split_name, tsv_path in datasets:
        df = pd.read_csv(tsv_path, sep="\t")
        print(f"\nProcessing {split_name}: {len(df)} samples")

        for idx, row in df.iterrows():
            sample_id = str(row["id"])
            if sample_id in seen_ids:
                raise ValueError(
                    f"Duplicate id '{sample_id}' found in {split_name} "
                    f"({tsv_path}) -- ids must be unique across train/val/test "
                    f"since split is not tracked in the saved pkl files.")
            seen_ids.add(sample_id)

            text_pooled, text_tok = _encode_with_tokens(
                embedder, processor, "text", text=str(row["text"]))
            video_pooled, video_tok = _encode_with_tokens(
                embedder, processor, "video", video_path=str(row["video_path"]))
            audio_pooled, audio_tok = _encode_with_tokens(
                embedder, processor, "audio", video_path=str(row["video_path"]))

            all_ids.append(sample_id)
            all_labels.append(str(row["label"]) if "label" in df.columns else None)

            pooled["text"].append(text_pooled)
            pooled["video"].append(video_pooled)
            pooled["audio"].append(audio_pooled)

            tokens["text"][sample_id]  = torch.from_numpy(text_tok)
            tokens["video"][sample_id] = torch.from_numpy(video_tok)
            tokens["audio"][sample_id] = torch.from_numpy(audio_tok)

            print(f"{split_name}: {idx + 1}/{len(df)}  id={sample_id}  "
                  f"(text={text_tok.shape[0]} video={video_tok.shape[0]} "
                  f"audio={audio_tok.shape[0]} tokens)")

    # ---- pooled embeddings: {ids, embed} per modality ----
    for modality in ("text", "video", "audio"):
        path = os.path.join(out_dir, f"pooled_{modality}.pkl")
        data = {
            "ids": all_ids,
            "embed": torch.tensor(np.array(pooled[modality]), dtype=torch.float32),
        }
        with open(path, "wb") as f:
            pickle.dump(data, f)
        print(f"Saved {path}  embed shape={tuple(data['embed'].shape)}")

    # ---- token embeddings: {id: tensor[seq_len, hidden_size]} per modality ----
    for modality in ("text", "video", "audio"):
        path = os.path.join(out_dir, f"tokens_{modality}.pkl")
        with open(path, "wb") as f:
            pickle.dump(tokens[modality], f)
        print(f"Saved {path}  ({len(tokens[modality])} samples)")

    # labels saved alongside, since they're cheap and useful downstream
    labels_path = os.path.join(out_dir, "labels.pkl")
    with open(labels_path, "wb") as f:
        pickle.dump({"ids": all_ids, "labels": all_labels}, f)
    print(f"Saved {labels_path}")


def load_pooled(out_dir, modality):
    """Returns (ids: list[str], embed: torch.FloatTensor [N, embed_dim])."""
    with open(os.path.join(out_dir, f"pooled_{modality}.pkl"), "rb") as f:
        d = pickle.load(f)
    return d["ids"], d["embed"]


def load_tokens(out_dir, modality, sample_id=None):
    """
    Returns the full {id: tensor[seq_len, hidden_size]} dict for a modality.
    If sample_id is given, returns just that one tensor instead.
    """
    with open(os.path.join(out_dir, f"tokens_{modality}.pkl"), "rb") as f:
        d = pickle.load(f)
    return d[sample_id] if sample_id is not None else d


def _macro_f1(y_true, y_pred, num_classes):
    f1s = []
    for c in range(num_classes):
        tp = int(((y_pred == c) & (y_true == c)).sum())
        fp = int(((y_pred == c) & (y_true != c)).sum())
        fn = int(((y_pred != c) & (y_true == c)).sum())
        if tp + fp + fn == 0:          # class absent from both -> ignore
            continue
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1s.append(2 * prec * rec / (prec + rec) if (prec + rec) else 0.0)
    return float(np.mean(f1s)) if f1s else 0.0


@torch.no_grad()
def get_modality_logits(embedder, modality, raw_emb):
    """
    raw_emb: numpy array, the RAW (un-normalized) embedding for a single
    modality, single sample (shape [embed_dim]).
    Returns numpy array of classifier logits, shape [num_classes].
    """
    head = {"text": embedder.classifier_text,
            "video": embedder.classifier_video,
            "audio": embedder.classifier_audio}[modality]
    e = torch.tensor(raw_emb, dtype=torch.float32, device="cuda").unsqueeze(0)
    e = safe_normalize(e, dim=-1)
    return head(e).float().cpu().numpy()[0]


@torch.no_grad()
def evaluate(tsv_path, k_values=(1, 5)):
    """
    Faithful evaluation of the fine-tuned OmniEmbedder, loaded strictly from
    OUTPUT_DIR on disk.

      * Cross-modal retrieval     -> per-modality L2-normalized embeddings
      * Fused classification      -> concat-THEN-normalize, fused classifier
      * Per-modality classification -> each modality normalized on its own,
                                        its own dedicated head
    """
    embedder, processor = _load_for_inference()
    label2id = _load_label_map()
    num_classes = len(label2id)

    df = pd.read_csv(tsv_path, sep="\t")
    has_labels = "label" in df.columns

    raw_t, raw_v, raw_a, y_true = [], [], [], []
    N = len(df)
    for idx, row in df.iterrows():
        raw_t.append(_encode_raw(embedder, processor, "text",  text=str(row["text"])))
        raw_v.append(_encode_raw(embedder, processor, "video", video_path=str(row["video_path"])))
        raw_a.append(_encode_raw(embedder, processor, "audio", video_path=str(row["video_path"])))
        if has_labels:
            y_true.append(label2id[str(row["label"])])
        print(f"{idx + 1}/{N}", flush=True)

    T = np.stack(raw_t); V = np.stack(raw_v); A = np.stack(raw_a)

    # ---------- cross-modal retrieval ----------
    def l2(x):
        return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-8)

    Tn, Vn, An = l2(T), l2(V), l2(A)
    ks = [k for k in k_values if k <= N]

    def recall_at_k(q, g):
        sim = q @ g.T
        order = np.argsort(-sim, axis=1)
        gold = np.arange(N)[:, None]
        ranks = (order == gold).argmax(axis=1)
        return {k: float((ranks < k).mean()) for k in ks}

    print(f"\n=== Cross-modal retrieval (N={N}) ===")
    pairs = {
        "text  -> video": (Tn, Vn), "video -> text ": (Vn, Tn),
        "text  -> audio": (Tn, An), "audio -> text ": (An, Tn),
        "video -> audio": (Vn, An), "audio -> video": (An, Vn),
    }
    for name, (q, g) in pairs.items():
        r = recall_at_k(q, g)
        print(name, "  ".join(f"R@{k}={v:.4f}" for k, v in r.items()))

    if not has_labels:
        print("\n(no 'label' column -> classification metrics skipped)")
        return

    y_true = np.array(y_true)

    # ---------- fused classification (concat THEN normalize) ----------
    cat = np.concatenate([T, V, A], axis=1)
    zf = cat / (np.linalg.norm(cat, axis=1, keepdims=True) + 1e-8)
    zf_t = torch.tensor(zf, dtype=torch.float32, device="cuda")
    logits = embedder.classifier(zf_t).float().cpu().numpy()
    y_pred = logits.argmax(1)
    acc = float((y_pred == y_true).mean())
    macro_f1 = _macro_f1(y_true, y_pred, num_classes)
    print(f"\n=== Fused classification (N={N}, classes={num_classes}) ===")
    print(f"accuracy : {acc:.4f}")
    print(f"macro-F1 : {macro_f1:.4f}")

    # ---------- per-modality classification (each normalized on its own) ----------
    print(f"\n=== Per-modality classification (N={N}, classes={num_classes}) ===")
    for name, raw, head in [("text", T, embedder.classifier_text),
                             ("video", V, embedder.classifier_video),
                             ("audio", A, embedder.classifier_audio)]:
        n = raw / (np.linalg.norm(raw, axis=1, keepdims=True) + 1e-8)
        n_t = torch.tensor(n, dtype=torch.float32, device="cuda")
        lg = head(n_t).float().cpu().numpy()
        yp = lg.argmax(1)
        acc_m = float((yp == y_true).mean())
        f1_m = _macro_f1(y_true, yp, num_classes)
        print(f"[{name:5s}] accuracy={acc_m:.4f}  macro-F1={f1_m:.4f}")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "train"
    if cmd == "train":
        train()
    elif cmd == "test":
        # Always loads strictly from OUTPUT_DIR on disk -- run this as a
        # separate process after training finishes, e.g.:
        #   python train_omni_embed.py train
        #   python train_omni_embed.py test test1.tsv
        tsv = sys.argv[2] if len(sys.argv) > 2 else TEST_TSV
        evaluate(tsv)
    elif cmd == "extract":
        # Saves pooled embeddings + full per-token hidden states, id-wise,
        # for train/val/test, loading the model strictly from OUTPUT_DIR:
        #   python train_omni_embed.py extract ./embeddings_out
        out_dir = sys.argv[2] if len(sys.argv) > 2 else "./embeddings_out"
        extract_embeddings_and_tokens(TRAIN_TSV, VAL_TSV, TEST_TSV, out_dir)
    else:
        raise SystemExit("usage: train | test <tsv> | extract <out_dir>")
