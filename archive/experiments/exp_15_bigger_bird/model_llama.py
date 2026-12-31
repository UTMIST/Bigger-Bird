"""Exp 15 — BiggerBird (block-sparse with diverse selection) on R1-Distill-Llama-8B.

Block-sparse attention combining:
  (1) Local window: nearby blocks (sliding window at block granularity)
  (2) Global anchors: first and last blocks (always attended to)
  (3) Top-k block selection: block-mean routing picks most relevant blocks
  (4) Optional teleports: biased random blocks toward high-gate tokens

This is a Llama-3 port of the original BigBird-based experiment. The original
patched BigBirdBlockSparseAttention (890 lines); this port reimplements the
sparse pattern as a LlamaSparseAttention subclass using gather-indices attention.

Key simplification: the original's MMR diversity, prototype selection, and
share-stride layers are collapsed into block-mean top-k routing + local window
+ globals. The core sparse pattern (O(N * M) instead of O(N²)) is preserved.
"""

import os
import torch
import torch.nn as nn
import torch.nn.functional as F

from bigger_bird.kernels.gather_autograd import gather_attention_autograd
from bigger_bird.kernels.routed_window_autograd import routed_window_attention_autograd

from bigger_bird.patches.llama.llama_patched_model import (
    LlamaSparseAttention,
    LlamaPatchedModel,
    apply_lora,
)
from bigger_bird.attention.sparse_attn_utils import last_query_topk_indices


class BiggerBirdAttention(LlamaSparseAttention):
    def __init__(
        self,
        base_attn,
        fragment_size: int = 128,
        max_k: int = 64,
        min_k: int = 56,
        globals_per_head: int = 6,
        teleports_per_head: int = 4,
        teleport_bias_frac: float = 0.75,
        use_teleports: bool = False,
        use_triton: bool = False,
    ):
        super().__init__(base_attn)
        self.fragment_size = fragment_size
        self.max_k = max_k
        self.min_k = min_k
        self.globals_per_head = globals_per_head
        self.teleports_per_head = teleports_per_head
        self.teleport_bias_frac = teleport_bias_frac
        self.use_teleports = use_teleports

    def forward(self, hidden_states, **kwargs):
        self._hidden_states = hidden_states
        return super().forward(hidden_states, **kwargs)

    def _block_means(self, K, n_blocks, blk):
        """Mean-pool keys into block representatives [BH, n_blocks, D]."""
        bh, src_len, dim = K.shape
        pad = (blk - src_len % blk) % blk
        if pad:
            K = F.pad(K, (0, 0, 0, pad))
        n_actual = K.size(1) // blk
        means = K.view(bh, n_actual, blk, dim).mean(dim=2)
        if n_actual < n_blocks:
            # Pad with zeros
            extra = torch.zeros(bh, n_blocks - n_actual, dim, device=K.device, dtype=K.dtype)
            means = torch.cat([means, extra], dim=1)
        return means

    def sparse_attention(self, Q, K, V, token_mask, bsz, num_heads, is_causal=False):
        BH, tgt_len, _ = Q.shape
        src_len = K.size(1)
        blk = self.fragment_size
        n_blocks = (src_len + blk - 1) // blk

        # Effective k scaled by sequence length
        k_eff = max(self.min_k, min(self.max_k, src_len))
        total_budget = k_eff + self.globals_per_head * blk
        if self.use_teleports:
            total_budget += self.teleports_per_head * blk

        # Causal mode: token-level content-based top-k routing + local window.
        # Uses last-query QK product (parameter-free) for routing, which finds
        # the needle by its distinctive content. Block-mean routing was tried
        # but dilutes the needle signal (the needle is only a few tokens in a
        # 128-token block, so the block mean is dominated by filler).
        # Global tokens (first/last) are added and deduplicated with the routed set.
        if is_causal:
            # Token-level top-k routing using low-rank QK product
            d_low = min(self.head_dim, 128)
            Q_low = Q[:, :, :d_low]
            K_low = K[:, :, :d_low]
            k_route = min(k_eff, src_len)
            routed_idx = last_query_topk_indices(
                Q_low, K_low, k_route, token_mask, bsz, num_heads,
            )  # [BH, k_route]

            # Expand [B, src_len] -> [BH, src_len]
            if token_mask is not None:
                key_mask = (
                    token_mask
                    .unsqueeze(1)
                    .expand(bsz, num_heads, src_len)
                    .reshape(BH, src_len)
                    .contiguous()
                )
            else:
                key_mask = None

            return routed_window_attention_autograd(
                Q,
                K,
                V,
                routed_idx,
                window_size=256,
                key_mask=key_mask,
                causal=True,
                scale=1.0,
            )

        # --- Bidirectional mode: original per-query block routing ---
        # --- Block-mean routing: pick top-k blocks per query ---
        k_blocks = max(1, k_eff // blk)
        k_blocks = min(k_blocks, n_blocks)
        block_means = self._block_means(K, n_blocks, blk)  # [BH, n_blocks, D]
        block_scores = torch.bmm(Q, block_means.transpose(1, 2))  # [BH, Tq, n_blocks]

        if token_mask is not None:
            block_starts = torch.arange(n_blocks, device=Q.device) * blk
            block_starts = block_starts.clamp(max=token_mask.size(-1) - 1)
            block_ok = token_mask[:, block_starts]  # [B, n_blocks]
            block_ok = (
                block_ok.unsqueeze(1)
                .expand(bsz, num_heads, n_blocks)
                .reshape(BH, 1, n_blocks)
                .expand(-1, tgt_len, -1)
            )
            block_scores = block_scores.masked_fill(~block_ok, torch.finfo(block_scores.dtype).min)

        _, top_blocks = torch.topk(block_scores, k=k_blocks, dim=-1)  # [BH, Tq, k_blocks]

        # --- Build token indices from selected blocks ---
        block_offset = torch.arange(blk, device=Q.device).view(1, 1, 1, blk)
        base_idx = (top_blocks.unsqueeze(2) * blk).unsqueeze(-1)
        selected_idx = (base_idx + block_offset).reshape(BH, tgt_len, k_blocks * blk)
        selected_idx = selected_idx.clamp(max=src_len - 1)

        # --- Add global tokens (first and last blocks) ---
        global_tokens = list(range(min(self.globals_per_head * blk // 2, src_len)))
        global_tokens += list(range(max(0, src_len - self.globals_per_head * blk // 2), src_len))
        global_tokens = sorted(set(global_tokens))
        global_idx = torch.tensor(global_tokens, device=Q.device, dtype=torch.long)
        global_idx = global_idx.unsqueeze(0).unsqueeze(0).expand(BH, tgt_len, -1)

        all_idx = torch.cat([selected_idx, global_idx], dim=-1)

        # --- Optional teleports: parameter-free random blocks (no learned gate) ---
        if self.use_teleports and self.teleports_per_head > 0:
            n_teleport_blocks = self.teleports_per_head
            n_random = n_teleport_blocks
            teleport_indices = []
            if n_random > 0:
                random_idx = torch.randint(0, src_len, (BH, tgt_len, n_random), device=Q.device)
                teleport_indices.append(random_idx)
            if teleport_indices:
                teleport_idx = torch.cat(teleport_indices, dim=-1)
                all_idx = torch.cat([all_idx, teleport_idx], dim=-1)


        # --- Fused Triton gather attention ---
        M = all_idx.size(-1)
        dim = self.head_dim

        # Compute token_mask expanded for gather
        if token_mask is not None:
            am_expanded = token_mask.unsqueeze(1).expand(
                bsz, num_heads, src_len
            ).reshape(BH, src_len)

            allowed = torch.gather(
                am_expanded.unsqueeze(1).expand(-1, tgt_len, -1),
                2,
                all_idx,
            )
        else:
            allowed = None

        Q = Q.contiguous()
        K = K.contiguous()
        V = V.contiguous()
        all_idx = all_idx.contiguous()

        if allowed is not None:
            allowed = allowed.contiguous()

        out = gather_attention_autograd(
            Q, K, V,
            all_idx,
            allowed,
            scale=1.0,
        )

        return out


def build_model(
    model_path: str = os.path.join(os.environ.get("SCRATCH", "/scratch/$USER"), "models", "DeepSeek-R1-Distill-Llama-8B"),
    fragment_size: int = 128,
    max_k: int = 64,
    min_k: int = 56,
    globals_per_head: int = 6,
    teleports_per_head: int = 4,
    use_teleports: bool = False,
    num_labels: int = 2,
    lora_r: int = 16,
    lora_alpha: int = 32,
    pooling: str = "last",
):
    model = LlamaPatchedModel.from_pretrained(
        model_path=model_path,
        attention_cls=BiggerBirdAttention,
        num_labels=num_labels,
        attn_kwargs={
            "fragment_size": fragment_size,
            "max_k": max_k,
            "min_k": min_k,
            "globals_per_head": globals_per_head,
            "teleports_per_head": teleports_per_head,
            "use_teleports": use_teleports,
            "use_triton": False,
        },
        pooling=pooling,
    )
    model = apply_lora(model, r=lora_r, lora_alpha=lora_alpha)
    return model
