"""
`BreakPFN`: Amortized In-Context Bayesian Change-Point Operator (`scratch/breakpfn/breakpfn_model.py`):
  End-to-end causal neural operator on pure-raw multi-scale Laplace/PIT tokens:
    1. `SharedRegimeEncoder`: maps `R_hist (B, 16, 48)` and `R_on (B, T, 48)` into `d = 96` latent regime space.
    2. `CausalSelectiveBackbone`: 4-block causal dilated depthwise-separable selective state-space conv (`d = 1, 2, 4, 8`).
    3. `InContextRegimeCrossAttention` (`use_in_context=True`):
         - 4-head cross-attention from online state `H_on (B, T, 96)` to historical prototypes `M_hist (B, 16, 96)` (`O(1)` per tick!),
         - In-Context Free-Energy OOD scores (`-logsumexp`, max-logit, attention entropy),
         - In-Context Neural Null Normalization (`IC-N3`: `(H_on - mu_ctx) / sigma_ctx` + min-prototype distance),
         - Decay-Free Causal Energy Contrasts (`anti-ratchet` lag differences, zero running-max saturation!).
    4. Clean ablation support (`use_in_context`, `synth_pretrain`, `distill_weight`, `z2_tta`) for Table 1 & Table 2!
"""
from __future__ import annotations

import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class SwiGLUResBlock(nn.Module):
    def __init__(self, d: int, mult: int = 2, dropout: float = 0.10):
        super().__init__()
        hid = d * mult
        self.ln = nn.LayerNorm(d)
        self.fc_in = nn.Linear(d, 2 * hid)
        self.drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()
        self.fc_out = nn.Linear(hid, d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        g, v = self.fc_in(self.ln(x)).chunk(2, dim=-1)
        return x + self.fc_out(self.drop(F.silu(g) * v))


class CausalSelectiveBlock(nn.Module):
    """Exact causal dilated 3-tap selective state-space block via fused AMX/cuBLAS `Linear(3*d, 2*d)` (`O(1)` ring-buffer!)."""

    def __init__(self, d: int, dilation: int, dropout: float = 0.10):
        super().__init__()
        self.d_lag = int(dilation)
        self.ln = nn.LayerNorm(d)
        self.tap_gate = nn.Linear(3 * d, 2 * d)
        self.drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()
        self.pw_out = nn.Linear(d, d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, D)
        B, T, D = x.shape
        h = self.ln(x)
        d1 = self.d_lag
        d2 = 2 * d1
        if T > d1:
            h1 = torch.cat([h.new_zeros((B, d1, D)), h[:, :-d1, :]], dim=1)
        else:
            h1 = h.new_zeros((B, T, D))
        if T > d2:
            h2 = torch.cat([h.new_zeros((B, d2, D)), h[:, :-d2, :]], dim=1)
        else:
            h2 = h.new_zeros((B, T, D))
        g, v = self.tap_gate(torch.cat([h2, h1, h], dim=-1)).chunk(2, dim=-1)
        return x + self.pw_out(self.drop(torch.sigmoid(g) * F.silu(v)))


class BreakPFN(nn.Module):
    def __init__(
        self,
        n_raw_ch: int = 48,
        d_model: int = 96,
        n_heads: int = 4,
        n_blocks: int = 4,
        use_in_context: bool = True,
        dropout: float = 0.12,
    ):
        super().__init__()
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.d_head = d_model // n_heads
        self.use_in_context = bool(use_in_context)

        # 1. Shared Regime Encoder applied to BOTH R_hist (B, K, 48) and R_on (B, T, 48)
        self.in_proj = nn.Linear(n_raw_ch, d_model)
        self.enc_block = SwiGLUResBlock(d_model, mult=2, dropout=dropout)
        self.enc_ln = nn.LayerNorm(d_model)

        # 2. Causal Selective State-Space / Dilated Backbone on online stream
        self.blocks = nn.ModuleList(
            [CausalSelectiveBlock(d_model, dilation=(1 << i), dropout=dropout) for i in range(n_blocks)]
        )
        self.on_ln = nn.LayerNorm(d_model)

        if self.use_in_context:
            self.w_q = nn.Linear(d_model, d_model, bias=False)
            self.w_k = nn.Linear(d_model, d_model, bias=False)
            self.w_v = nn.Linear(d_model, d_model, bias=False)
            self.w_o = nn.Linear(d_model, d_model, bias=False)
            # Readout input: r_attn (D) + delta_h (D) + h_on (D) + OOD energy/entropy/lags (36) + meta (3)
            in_read = 3 * d_model + 3 * (3 * n_heads) + 2 + 3
        else:
            # Matched-capacity non-contextual readout: h_on (D) + lag4 (D) + lag16 (D) + meta (3)
            in_read = 3 * d_model + 3

        self.read_proj = nn.Linear(in_read, d_model)
        self.read_block = SwiGLUResBlock(d_model, mult=2, dropout=dropout)
        self.head = nn.Linear(d_model, 1)

        z2_sgn = torch.ones(n_raw_ch, dtype=torch.float32)
        if n_raw_ch == 48:
            for b in range(4):
                for j in (0, 1, 5):
                    z2_sgn[b * 12 + j] = -1.0
        self.register_buffer("z2_mask", z2_sgn)

    def _forward_single(
        self,
        r_hist: torch.Tensor,
        r_on: torch.Tensor,
        t_ticks: torch.Tensor,
        h_lens: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
          `r_hist`: `(B, K=16, 48)` historical anchor tokens
          `r_on`:   `(B, T, 48)` online causal tokens
          `t_ticks`: `(B, T)` online tick indices (`0, stride, 2*stride, ...`)
          `h_lens`:  `(B,)` historical segment lengths `H`
        Returns:
          `logits`: `(B, T)` online break logits `z_PFN(t)`
        """
        B, T, _ = r_on.shape
        D = self.d_model

        u_on = self.enc_ln(self.enc_block(F.silu(self.in_proj(r_on))))
        h_on = u_on
        for blk in self.blocks:
            h_on = blk(h_on)
        h_on = self.on_ln(h_on)  # (B, T, D)

        t_f = t_ticks.float()
        meta_t = torch.log1p(t_f.clamp_min(0.0)) / 7.0  # (B, T)
        meta_h = (torch.log1p(h_lens.float().clamp_min(1.0)) / 8.0).unsqueeze(1).expand(B, T)
        meta_rat = torch.log1p(t_f.clamp_min(0.0) / h_lens.float().clamp_min(1.0).unsqueeze(1))
        meta = torch.stack([meta_t, meta_h, meta_rat], dim=-1)  # (B, T, 3)

        if self.use_in_context:
            m_hist = self.enc_ln(self.enc_block(F.silu(self.in_proj(r_hist))))  # (B, K, D)
            K_tok = m_hist.shape[1]
            H_a = self.n_heads
            d_h = self.d_head

            q = self.w_q(h_on).view(B, T, H_a, d_h).transpose(1, 2)       # (B, H_a, T, d_h)
            k = self.w_k(m_hist).view(B, K_tok, H_a, d_h).transpose(1, 2) # (B, H_a, K, d_h)
            v = self.w_v(m_hist).view(B, K_tok, H_a, d_h).transpose(1, 2) # (B, H_a, K, d_h)

            scores = torch.matmul(q, k.transpose(-2, -1)) * (1.0 / math.sqrt(float(d_h)))  # (B, H_a, T, K)
            attn = F.softmax(scores, dim=-1)
            ctx = torch.matmul(attn, v).transpose(1, 2).contiguous().view(B, T, D)
            r_attn = h_on - self.w_o(ctx)

            # In-Context OOD Free Energy, Max-Similarity, and Entropy per head -> (B, T, 3*H_a)
            free_e = -(torch.logsumexp(scores, dim=-1) - math.log(float(K_tok))).transpose(1, 2)  # (B, T, H_a)
            max_s = (-scores.max(dim=-1).values).transpose(1, 2)                                  # (B, T, H_a)
            ent = (-(attn * torch.log(attn.clamp_min(1e-7))).sum(dim=-1)).transpose(1, 2)         # (B, T, H_a)
            e_vec = torch.cat([free_e, max_s, ent], dim=-1)                                       # (B, T, 12)

            # Decay-free causal trajectory contrasts (NO monotonic ratchet!)
            e_init = e_vec[:, :1, :]
            e_lag4 = torch.cat([e_vec[:, :1, :].expand(B, min(4, T), -1), e_vec[:, :-4, :]], dim=1) if T > 4 else e_init.expand_as(e_vec)
            e_diff_init = e_vec - e_init
            e_diff_lag4 = e_vec - e_lag4

            # In-Context Neural Null Normalization (IC-N3) + Minimum Prototype Distance!
            mu_ctx = m_hist.mean(dim=1, keepdim=True)                      # (B, 1, D)
            sd_ctx = m_hist.std(dim=1, unbiased=False, keepdim=True) + 1e-3
            delta_h = ((h_on - mu_ctx) / sd_ctx).clamp(-8.0, 8.0)          # (B, T, D)

            # Pairwise standardized L2 distance to all K=16 historical prototypes: ||a - b||^2 = ||a||^2 + ||b||^2 - 2 a·b
            h_n = (h_on - mu_ctx) / sd_ctx                                 # (B, T, D)
            m_n = (m_hist - mu_ctx) / sd_ctx                               # (B, K, D)
            dist2 = (
                (h_n * h_n).sum(dim=-1, keepdim=True)
                + (m_n * m_n).sum(dim=-1).unsqueeze(1)
                - 2.0 * torch.matmul(h_n, m_n.transpose(1, 2))
            ).clamp_min(0.0) / float(D)                                    # (B, T, K)
            d_min = torch.sqrt(dist2.min(dim=-1, keepdim=True).values + 1e-6)
            d_avg = torch.sqrt(dist2.mean(dim=-1, keepdim=True) + 1e-6)

            feat = torch.cat([r_attn, delta_h, h_on, e_vec, e_diff_init, e_diff_lag4, d_min, d_avg, meta], dim=-1)
        else:
            h_lag4 = torch.cat([h_on[:, :1, :].expand(B, min(4, T), -1), h_on[:, :-4, :]], dim=1) if T > 4 else h_on
            h_lag16 = torch.cat([h_on[:, :1, :].expand(B, min(16, T), -1), h_on[:, :-16, :]], dim=1) if T > 16 else h_on
            feat = torch.cat([h_on, h_on - h_lag4, h_on - h_lag16, meta], dim=-1)

        z = self.head(self.read_block(F.silu(self.read_proj(feat)))).squeeze(-1)
        return z

    def forward(
        self,
        r_hist: torch.Tensor,
        r_on: torch.Tensor,
        t_ticks: torch.Tensor,
        h_lens: torch.Tensor,
        symmetric_z2: bool = False,
    ) -> torch.Tensor:
        if not symmetric_z2:
            return self._forward_single(r_hist, r_on, t_ticks, h_lens)
        m = self.z2_mask
        rh_cat = torch.cat([r_hist, r_hist * m], dim=0)
        ro_cat = torch.cat([r_on, r_on * m], dim=0)
        tt_cat = torch.cat([t_ticks, t_ticks], dim=0)
        hl_cat = torch.cat([h_lens, h_lens], dim=0)
        z_cat = self._forward_single(rh_cat, ro_cat, tt_cat, hl_cat)
        z_p, z_m = z_cat.chunk(2, dim=0)
        return 0.5 * (z_p + z_m)


def cross_sectional_slice_auc_loss(logits: torch.Tensor, targets: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """
    Differentiable Cross-Sectional `wTS-AUC` Surrogate Loss at matched tick positions `t`:
      Directly trains `BreakPFN` to align cross-sectional logits across DIFFERENT concurrent streams at time `t`!
    """
    # logits, targets, mask: (B, T)
    B, T = logits.shape
    if B < 4 or T == 0:
        return logits.sum() * 0.0
    # Sample up to 16 time columns across T to keep O(B^2 * 16) ultra-fast!
    step = max(1, T // 16)
    cols = torch.arange(0, T, step, device=logits.device)[:16]
    loss_acc = logits.sum() * 0.0
    n_valid = 0
    for c in cols:
        m = mask[:, c]
        if int(m.sum()) < 4:
            continue
        zc = logits[m, c]
        yc = targets[m, c]
        pos = zc[yc > 0.5]
        neg = zc[yc <= 0.5]
        if pos.numel() == 0 or neg.numel() == 0:
            continue
        # Pairwise logistic ranking loss: log(1 + exp(-(z_pos - z_neg - 0.5)))
        diff = pos.unsqueeze(1) - neg.unsqueeze(0) - 0.5
        loss_acc = loss_acc + F.softplus(-diff).mean()
        n_valid += 1
    return loss_acc / float(max(n_valid, 1))
