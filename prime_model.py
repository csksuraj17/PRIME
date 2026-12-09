"""PRIME modality diagnostics, residual restoration, fusion and training objectives."""
import math
import torch
from torch import nn
import torch.nn.functional as F

def masked_mean(x, mask):
    m = mask.unsqueeze(-1)
    return (x * m).sum(dim=1) / m.sum(dim=1).clamp(min=1e-6)


class AttnPool(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.score = nn.Linear(dim, 1)

    def forward(self, x, mask):
        s = self.score(x).squeeze(-1)
        s = s.masked_fill(mask < 0.5, float('-inf'))
        a = torch.softmax(s, dim=1).unsqueeze(-1)
        return (x * a).sum(dim=1)


class ProjectionHead(nn.Module):
    def __init__(self, in_dim, out_dim=256, hidden=None):
        super().__init__()
        hidden = hidden or max(out_dim, in_dim // 4)
        self.proj = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.GELU(), nn.LayerNorm(hidden),
            nn.Linear(hidden, out_dim), nn.GELU(), nn.LayerNorm(out_dim),
        )

    def forward(self, x):
        return self.proj(x)


class PrototypeBank(nn.Module):
    def __init__(self, dim, num_classes, protos_per_class=4, tau=1.0):
        super().__init__()
        self.num_classes = num_classes
        self.ppc = protos_per_class
        self.tau = tau
        self.memory = nn.Parameter(torch.randn(num_classes * protos_per_class, dim) * 0.02)
        nn.init.xavier_uniform_(self.memory)
        self.register_buffer("class_ids", torch.arange(num_classes).repeat_interleave(protos_per_class))

    def read(self, query):
        sim = (query @ self.memory.t()) / self.tau           # [B,M]
        attn = torch.softmax(sim, dim=-1)
        return attn @ self.memory, attn                      # retrieved [B,D], attn [B,M]

class ProbeEnsemble(nn.Module):
    def __init__(self, dim, num_classes, k=5):
        super().__init__()
        self.heads = nn.ModuleList([nn.Linear(dim, num_classes) for _ in range(k)])

    def forward(self, x):
        probs = torch.stack([torch.softmax(h(x), dim=-1) for h in self.heads], dim=0)  # [K,B,C]
        var = probs.var(dim=0).sum(dim=-1)                   # [B] disagreement
        mean_logits = torch.stack([h(x) for h in self.heads], 0).mean(0)
        return mean_logits, var


def energy_score(logits):
    # low energy = confident / in-distribution
    return -torch.logsumexp(logits, dim=-1)


def js_divergence(p, q, eps=1e-8):
    p = p.clamp(min=eps); q = q.clamp(min=eps)
    m = 0.5 * (p + q)
    kl = lambda a, b: torch.sum(a * (a.log() - b.log()), dim=-1)
    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


DIAG_FAMILIES = ["conf", "epi", "rel", "mag"]


class SetTransformerRouter(nn.Module):
    def __init__(self, num_modalities, diag_dim, d_model=64, heads=4, layers=2, contextual=True):
        super().__init__()
        self.contextual = contextual
        self.embed = nn.Linear(diag_dim, d_model)
        self.mod_emb = nn.Parameter(torch.randn(num_modalities, d_model) * 0.02)
        if contextual:
            enc = nn.TransformerEncoderLayer(d_model, heads, dim_feedforward=2 * d_model, batch_first=True, dropout=0.1)
            self.encoder = nn.TransformerEncoder(enc, num_layers=layers)
        else:
            self.encoder = nn.Sequential(nn.GELU(), nn.Linear(d_model, d_model), nn.GELU())
        self.head = nn.Linear(d_model, 1)

    def forward(self, diag):                                 # diag: [B, M, Dd]
        h = self.embed(diag) + self.mod_emb.unsqueeze(0)
        h = self.encoder(h) if self.contextual else self.encoder(h)
        s = self.head(h).squeeze(-1)                         # [B, M]  log-variance
        return s


class RestorationGenerator(nn.Module):
    def __init__(self, dim, n_cond, bank, variational=True, latent=64, mode="concat"):
        super().__init__()
        self.variational = variational
        self.bank = bank
        self.mode = mode  # "concat" | "per_source"
        
        # Query network: takes ONLY context (other modalities), learns semantic direction
        cond_w = dim if mode == "per_source" else dim * n_cond
        self.query = nn.Sequential(
            nn.Linear(cond_w, 2 * dim),
            nn.GELU(),
            nn.Linear(2 * dim, dim)
        )
        
        # Decoder: takes [prototype (semantic guidance) + target (h_m as reference)]
        decoder_in = dim + dim  # prototype + h_m
        if variational:
            self.to_mu = nn.Linear(cond_w, latent)
            self.to_logvar = nn.Linear(cond_w, latent)
            decoder_in += latent
        
        self.decoder = nn.Sequential(
            nn.Linear(decoder_in, 2 * dim),
            nn.GELU(),
            nn.Linear(2 * dim, dim)  # outputs RESIDUAL (delta)
        )
 
    def _generate_residual(self, context, target):
        # Query reads semantic direction from context alone
        q = self.query(context)
        
        # Read prototype: semantic guidance for this class
        proto, attn = self.bank.read(q)  # proto [B, D], attn [B, M]
        
        # Decoder input: [prototype (semantic) + target (reference position)]
        decoder_input = torch.cat([proto, target], dim=-1)
        
        if self.variational:
            mu = self.to_mu(context)
            logvar = self.to_logvar(context)
            z = mu + torch.exp(0.5 * logvar) * torch.randn_like(mu) if self.training else mu
            decoder_input = torch.cat([decoder_input, z], dim=-1)
            kl = -0.5 * torch.mean(torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=1))
        else:
            kl = torch.zeros((), device=context.device)
        
        # Decoder outputs residual: how to move from target toward proto
        delta = self.decoder(decoder_input)
        
        return delta, attn, kl
 
    def forward(self, target, cond_list, labels=None, source_mods=None, s_pre=None, present_mods=None):
        if self.mode == "per_source":
            # Generate residual from each source modality independently, then combine
            deltas, attns, kl_total = [], [], 0.0
            masks = []  # [B] mask per source
            
            # Compute per-sample masks for all sources first
            for src_idx, h_o in enumerate(cond_list):
                if source_mods is not None and s_pre is not None and present_mods is not None:
                    source_mod_name = source_mods[src_idx]
                    source_mod_idx = present_mods.index(source_mod_name)
                    s_source = s_pre[:, source_mod_idx]  # [B] log-variance
                    
                    # Convert to precision: high precision = low variance
                    prec = torch.exp(-s_source.clamp(-6, 6))  # [B]
                    
                    # Automatic threshold: median precision across batch
                    # If source precision is below median, it's weak → mask out
                    median_prec = torch.median(prec)
                    mask = (prec >= median_prec).float()  # [B], automatic threshold
                else:
                    mask = torch.ones(target.size(0), device=target.device, dtype=torch.float32)
                
                masks.append(mask)
            
            # Generate residuals and apply masks
            for src_idx, h_o in enumerate(cond_list):
                delta, attn, kl = self._generate_residual(h_o, target)
                
                # Apply mask: weak source contribution → 0
                mask = masks[src_idx]
                delta_masked = delta * mask.unsqueeze(-1)  # [B, D] * [B, 1]
                
                deltas.append(delta_masked)
                attns.append(attn)
                kl_total = kl_total + kl
            
            # Normalize by valid count per sample
            Delta = torch.stack(deltas, dim=1)  # [B, num_sources, D]
            Mask = torch.stack(masks, dim=1)    # [B, num_sources]
            valid_count = Mask.sum(dim=1, keepdim=True).clamp(min=1)  # [B, 1]
            
            # Average only over strong sources
            delta_combined = Delta.sum(dim=1) / valid_count  # [B, D]
            
            # Attention: average only strong sources
            attn_combined = torch.zeros_like(attns[0])
            for attn, mask in zip(attns, masks):
                attn_combined = attn_combined + attn * mask.unsqueeze(-1)
            attn = attn_combined / valid_count  # [B, num_protos]
            
            return delta_combined, attn, kl_total / len(cond_list)
        else:
            # Concat mode: concatenate all context modalities
            context = torch.cat(cond_list, dim=-1)
            return self._generate_residual(context, target)

def corrupt_tokens(tokens, mask, severity, kind):
    """tokens:[B,T,D] mask:[B,T] severity:[B] in [0,1]. Returns corrupted tokens."""
    B, T, D = tokens.shape
    out = tokens.clone()
    s = severity.view(B, 1, 1)
    if kind == "noise":
        std = tokens.detach().std() + 1e-6
        out = out + s * torch.randn_like(out) * std * 3.0
    elif kind == "mask":
        keep = (torch.rand(B, T, device=tokens.device) > severity.view(B, 1)).float()
        keep = keep * mask + (1 - mask) * 0.0
        out = out * keep.unsqueeze(-1)
    elif kind == "shuffle":
        for b in range(B):
            if severity[b] > 0:
                Tb = int(mask[b].sum().item())
                if Tb > 1:
                    perm = torch.randperm(Tb, device=tokens.device)
                    out[b, :Tb] = out[b, perm]
    return out

class FocalLoss(nn.Module):
    def __init__(self, gamma=2.0, weight=None, label_smoothing=0.0):
        super().__init__()
        self.gamma, self.weight, self.ls = gamma, weight, label_smoothing

    def forward(self, logits, target):
        ce = F.cross_entropy(logits, target, weight=self.weight,
                             label_smoothing=self.ls, reduction='none')
        pt = torch.exp(-ce)
        return ((1 - pt) ** self.gamma * ce).mean()


# ============================================================================
# the framework
# ============================================================================
class PRIMEClassifier(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.tau = 0.65
        self.num_classes = cfg["num_classes"]
        self.embed_dim = cfg.get("embed_dim", 256)
        self.modality = cfg.get("modality", "ta_v_")
        self.pool = cfg.get("pool", "attn")
        self.diag_families = cfg.get("diag_families", list(DIAG_FAMILIES))
        self.use_het = cfg.get("use_het", True)
        self.use_severity = cfg.get("use_severity", True)
        self.use_restore = cfg.get("use_restore", True)
        self.use_gen_cls = cfg.get("use_gen_cls", True)
        self.fusion = cfg.get("fusion", "precision")
        self.corrupt_prob = cfg.get("corrupt_prob", 0.4)
        self.train_corruption_family = cfg.get("train_corruption_family", "mixed")
        self._last_rebuttal_trace = None
        self.gen_cond = cfg.get("gen_cond", "concat")
        self.w_restore = cfg.get("w_restore", 1.0)
        self.w_gen_cls = cfg.get("w_gen_cls", 0.5)
        self.use_proto_t = cfg.get("use_proto_t", True)
        self.use_pcls_t = cfg.get("use_pcls_t", True)
        self.use_kl= cfg.get("use_kl", True)
        self.depth = cfg.get("depth", 2)
        print(self.use_pcls_t)

        D = self.embed_dim
        in_dims = cfg.get("in_dims", {"t": 3584, "a": 3584, "v": 3584})

        # present modalities + enhancement targets (underscore = enhanced)
        if self.modality in ["tav", "t_av", "ta_v", "tav_", "t_av_", "ta_v_", "t_a_v", "t_a_v_"]:
            self.present = ["t", "a", "v"]
        elif self.modality in ["ta", "ta_", "t_a"]:
            self.present = ["t", "a"]
        elif self.modality in ["tv", "tv_", "t_v"]:
            self.present = ["t", "v"]
        elif self.modality in ["av", "av_", "a_v","a_v_"]:
            self.present = ["a", "v"]
        else:
            raise ValueError(self.modality)
        self.enhanced = []
        if self.modality in ["t_a", "t_v", "t_av", "t_a_v","t_av_","t_a_v_"]:
            self.enhanced.append("t")
        if self.modality in ["ta_v", "ta_v_", "t_a_v_"]:
            self.enhanced.append("a")
        if self.modality in ["tav_", "ta_v_", "t_av_", "t_a_v_"]:
            self.enhanced.append("v")
        self.M = len(self.present)

        self.proj = nn.ModuleDict({m: ProjectionHead(in_dims.get(m, 3584), D) for m in self.present})
        if self.pool == "attn":
            self.pooler = nn.ModuleDict({m: AttnPool(D) for m in self.present})

        # per-modality auxiliary classifier (gives confidence/energy + het supervision)
        self.aux = nn.ModuleDict({m: nn.Linear(D, self.num_classes) for m in self.present})
        self.probe = nn.ModuleDict({m: ProbeEnsemble(D, self.num_classes, cfg.get("probe_k", 5))
                                    for m in self.present})

        self.banks = nn.ModuleDict({m: PrototypeBank(D, self.num_classes,
                                                     cfg.get("protos_per_class", 4))
                                    for m in self.enhanced})
        # RESIDUAL generators: condition on the OTHER present modalities (never h_m directly in query)
        self.generators = nn.ModuleDict()
        for m in self.enhanced:
            n_cond = self.M - 1
            self.generators[m] = RestorationGenerator(D, n_cond, self.banks[m],
                        variational=cfg.get("variational", True),
                        mode=self.gen_cond)

        # contextual reliability router
        if not self.diag_families or not set(self.diag_families).issubset(DIAG_FAMILIES):
            raise ValueError(f"Choose diagnostic families from {DIAG_FAMILIES}")
        self.diag_dim = len(self.diag_families)
        self.router = SetTransformerRouter(self.M, self.diag_dim,layers=self.depth, contextual=cfg.get("contextual_router", True))
        self.diag_norm = nn.BatchNorm1d(self.diag_dim)

        if self.fusion == "learned":
            self.fusion_gate = nn.Linear(D, 1)

        self.classifier = nn.Sequential(
            nn.Linear(D, 128), nn.LayerNorm(128), nn.GELU(), nn.Dropout(0.1),
            nn.Linear(128, 64), nn.GELU(), nn.Dropout(0.1),
            nn.Linear(64, self.num_classes),
        )

    # ---------- helpers ----------
    def _pool(self, tok, mask, m):
        if self.pool == "attn":
            return self.pooler[m](tok, mask)
        return masked_mean(tok, mask)

    def _diagnostics(self, h, z, epi, p, consensus, m):
        feats = {}
        feats["conf"] = energy_score(z)
        feats["epi"] = epi
        feats["rel"] = js_divergence(p, consensus)
        feats["mag"] = h.norm(dim=-1)
        return torch.stack([feats[k] for k in self.diag_families], dim=-1)   # [B, Dd]

    def _reliability(self, H, Z, EPI, P, consensus):
        """Run diagnostics + router for a given set of per-modality features H. Returns
        s [B,M] (log-variance) and the raw diagnostic stack."""
        diag = torch.stack([self._diagnostics(H[m], Z[m], EPI[m], P[m], consensus, m)
                            for m in self.present], dim=1)        # [B,M,Dd]
        B, M, Dd = diag.shape
        # print(diag)
        # exit()
        diag = self.diag_norm(diag.reshape(B * M, Dd)).reshape(B, M, Dd)
        s = self.router(diag)                                    # [B,M]
        return s, diag

    def _aux_outputs(self, H):
        Z, EPI = {}, {}
        for m in self.present:
            mean_logits, var = self.probe[m](H[m])
            Z[m] = self.aux[m](H[m])
            EPI[m] = var
        P = {m: torch.softmax(Z[m], dim=-1) for m in self.present}
        consensus = torch.stack([P[m] for m in self.present], 0).mean(0)
        return Z, EPI, P, consensus

    # ---------- forward ----------
    def forward(self, batch, labels=None, corrupt=None, return_losses=True,
                eval_corruption=None, record_rebuttal=False):
        dev = next(self.parameters()).device
        corrupt = self.training if corrupt is None else corrupt

        toks = {m: batch[{"t": "text", "a": "audio", "v": "video"}[m]] for m in self.present}
        # expected each as dict with 'tokens'[B,T,D] and 'mask'[B,T]
        H_clean, H, sev_target = {}, {}, {}
        for m in self.present:
            tk_raw = toks[m]["tokens"].to(dev)
            mk = toks[m]["mask"].to(dev)
            tk = self.proj[m](tk_raw)                                    # [B,T,D_in] -> [B,T,D]
            H_clean[m] = self._pool(tk, mk, m)
            if eval_corruption is not None and m == eval_corruption["modality"]:
                # Controlled evaluation: same projected-space corruption as training.
                sev = torch.full((tk.size(0),), float(eval_corruption["severity"]), device=dev)
                tk_c = corrupt_tokens(tk, mk, sev, eval_corruption["kind"])
                H[m] = self._pool(tk_c, mk, m)
                sev_target[m] = sev
            elif corrupt and m in self.enhanced and self.corrupt_prob > 0:
                do = (torch.rand(tk.size(0), device=dev) < self.corrupt_prob).float()
                sev = do * torch.rand(tk.size(0), device=dev)            # severity in [0,1]
                kind = (self.train_corruption_family if self.train_corruption_family != "mixed"
                        else ["noise", "mask", "shuffle"][torch.randint(0, 3, (1,)).item()])
                tk_c = corrupt_tokens(tk, mk, sev, kind)                 # corrupt in projected space
                H[m] = self._pool(tk_c, mk, m)
                sev_target[m] = sev
            else:
                H[m] = H_clean[m]
                sev_target[m] = torch.zeros(tk.size(0), device=dev)

        # ----- PRE diagnostics + reliability (drives augmentation) -----
        Z, EPI, P, consensus = self._aux_outputs(H)
        s_pre, diag_pre = self._reliability(H, Z, EPI, P, consensus)
        w = torch.sigmoid(s_pre)                                          # weakness gate [B,M]

        # ----- RESIDUAL generative restoration of weak/enhanced modalities -----
        H_enh = dict(H)
        gen_store = {}
        kl_total = torch.zeros((), device=dev)

        if self.use_restore:
            for m in self.enhanced:
                src = [o for o in self.present if o != m]
                others = [H[o] for o in src]
                
                # Generator outputs RESIDUAL: Δh_m
                # Input: target=H[m] (reference), cond_list=others (context for semantic)
                # NEW: Pass source_mods, s_pre, present_mods for precision weighting
                delta, attn, kl = self.generators[m](
                    target=H[m], 
                    cond_list=others, 
                    labels=labels,
                    source_mods=src,         # list of source modality names
                    s_pre=s_pre,             # reliability scores for weighting
                    present_mods=self.present  # for indexing
                )
                
                # Store: delta, attn, clean reference, corrupted reference (for loss)
                gen_store[m] = (delta, attn, H_clean[m], H[m])
                kl_total = kl_total + kl
                H_enh[m] = H[m] + delta

            # ----- POST reliability on ENHANCED features (de-throttle) -> fusion precision -----
            Zp, EPIp, Pp, consensus_p = self._aux_outputs(H_enh)
            s_post, _ = self._reliability(H_enh, Zp, EPIp, Pp, consensus_p)
        else:
            s_post = s_pre

        # ----- FUSION -----
        stacked = torch.stack([H_enh[m] for m in self.present], dim=1)    # [B,M,D]
        if self.fusion == "precision":
            prec = torch.exp(-s_post.clamp(-6, 6))                        # [B,M]
            alpha = prec / prec.sum(dim=1, keepdim=True).clamp(min=1e-6)
        elif self.fusion == "learned":
            alpha = torch.softmax(self.fusion_gate(stacked).squeeze(-1), dim=1)
        else:
            alpha = torch.full((stacked.size(0), self.M), 1.0 / self.M, device=dev)

        h_fused = (alpha.unsqueeze(-1) * stacked).sum(dim=1)

        logits = self.classifier(h_fused)

        if record_rebuttal:
            # Eval-only diagnostics; detached to avoid retaining computational graphs.
            self._last_rebuttal_trace = {
                "weakness_pre": w.detach(),
                "weakness_post": torch.sigmoid(s_post).detach(),
                "error_pre": {m: (H[m] - H_clean[m]).norm(dim=-1).detach() for m in self.present},
                "error_post": {m: (H_enh[m] - H_clean[m]).norm(dim=-1).detach() for m in self.present},
            }
        if not return_losses:
            return logits, w, alpha 

        losses = self._losses(labels, logits, Z, s_pre, w, sev_target,
                              H_clean, gen_store, kl_total)
        return logits, w, losses

    # ---------- losses ----------
    def _losses(self, labels, logits, Z, s_pre, w, sev_target, H_clean, gen_store, kl_total):
        dev = logits.device
        zero = torch.zeros((), device=dev)
        L = {"het": zero, "sev": zero, "restore": zero, "gen_cls": zero,
             "kl": kl_total, "proto": zero, "pcls": zero}

        # heteroscedastic attenuation: precision-weighted per-modality CE + variance penalty
        if self.use_het and labels is not None:
            het = []
            for mi, m in enumerate(self.present):
                ce = F.cross_entropy(Z[m], labels, reduction='none')
                s_m = s_pre[:, mi]
                het.append((torch.exp(-s_m) * ce + 0.5 * s_m).mean())
            L["het"] = torch.stack(het).mean()

        # self-supervised severity regression: weakness must predict injected corruption
        if self.use_severity:
            sev_terms = []
            for mi, m in enumerate(self.present):
                if m in self.enhanced:
                    sev_terms.append(F.mse_loss(w[:, mi], sev_target[m]))
            L["sev"] = torch.stack(sev_terms).mean() if sev_terms else zero

        # ----- RESTORATION: residual supervision + dual class loss -----
        rest, gcls, proto_t, pcls_t = [], [], [], []

        for m in self.enhanced:
            if m not in gen_store:
                continue
            
            delta, attn, h_clean_m, h_corrupted_m = gen_store[m]
            
            # L_RES: supervise residual prediction
            # Ground truth: delta_target = H_clean[m] - H[m]  (where H[m] is possibly corrupted)
            if self.use_restore:
                delta_target = (h_clean_m - h_corrupted_m).detach()
                # MSE loss: model learns to predict the residual
                rest.append(F.mse_loss(delta, delta_target))
            
            # L_CLS^GEN: enhanced embedding should be class-discriminative
            # h_enh = h_corrupted_m + delta (the restored embedding)
            if self.use_gen_cls and labels is not None:
                h_enh_approx = h_corrupted_m + delta
                gcls.append(F.cross_entropy(self.aux[m](h_enh_approx), labels))
            
            # Prototype load-balance + class-alignment (unchanged)
            usage = attn.mean(0)
            if self.use_proto_t:
                proto_t.append(math.log(attn.size(1)) - (-(usage * (usage + 1e-8).log()).sum()))
            if labels is not None:
                B = attn.size(0)
                cls_scores = attn.new_zeros(B, self.num_classes)
                cls_scores.index_add_(1, self.banks[m].class_ids, attn)
                if self.use_pcls_t:
                    pcls_t.append(F.nll_loss(torch.log(cls_scores + 1e-8), labels))

        if rest: L["restore"] = torch.stack(rest).mean() * self.w_restore
        if gcls: L["gen_cls"] = torch.stack(gcls).mean() * self.w_gen_cls
        if proto_t: L["proto"] = torch.stack(proto_t).mean()
        if pcls_t: L["pcls"] = torch.stack(pcls_t).mean()
        
        return L


LOSS_KEYS = ["het", "sev", "restore", "gen_cls", "kl", "proto", "pcls"]


def build_loss_weights(args):
    return {
        "cls": args.w_cls, "het": args.w_het, "sev": args.w_sev,
        "restore": args.w_restore, "gen_cls": args.w_gen_cls,
        "kl": args.w_kl, "proto": args.w_proto, "pcls": args.w_pcls,
    }
