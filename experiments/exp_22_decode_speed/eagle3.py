"""EAGLE-3 drafter, hidden-state tapping, and hybrid tree construction (CPU + GPU, pure PyTorch).

Implements the EAGLE-3 draft model architecture matching SafeAILab/EAGLE (`eagle/model/cnets.py`,
`eagle/model/modeling_llama_kv.py`) and HF `yuhuili/EAGLE3-DeepSeek-R1-Distill-LLaMA-8B`:
  - Taps target hidden states immediately BEFORE layers `(2, L // 2, L - 3)` (outputs of layers `1, L // 2 - 1, L - 4`;
    for 32-layer Llama-8B: layers `(2, 16, 29)`).
  - Fuses the 3 tapped hidden states `[B, S, 3 * target_hidden]` via `fc` -> `[B, S, hidden]`.
  - Runs 1 Llama decoder layer (`midlayer`) whose attention takes `cat(input_layernorm(embed), hidden_norm(h))`
    (`[B, S, 2 * hidden]`) and adds the attention output to the pre-norm `hidden_states` residual.
  - Predicts over `draft_vocab_size` (e.g. 32000) via `lm_head(norm(h))` and maps draft ids to target ids via the
    additive offset buffer `target_id = draft_id + d2t[draft_id]`.
  - Dynamic RoPE handles arbitrary positions (8K / 32K / 128K+) without fixed-length cache overflow.

Hybrid tree construction merges the EAGLE-3 dynamic draft tree with Token Recycling and prompt-lookup branches into a
single deduplicated trie (<= 64 nodes), so a weak or out-of-window EAGLE draft never falls below the existing
model-free Token Recycling + prompt-lookup baseline. Greedy verification remains lossless.
"""
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from experiments.exp_22_decode_speed.spec_sim import Index, draft_pld
from experiments.exp_22_decode_speed.spec_tree_sim import template as tr_template


# --------------------------------------------------------------------------------------------- hidden-state tapping
def tap_layer_indices(num_hidden_layers: int) -> Tuple[int, int, int]:
    """Target decoder layer indices tapped BEFORE layer execution (SafeAILab/EAGLE modeling_llama_kv.py).

    For L = 32: (2, 16, 29). For small toy models (L < 7), indices are clamped into [0, L - 1] so three
    hidden states are still produced.
    """
    if num_hidden_layers < 1:
        raise ValueError(f"num_hidden_layers must be >= 1, got {num_hidden_layers}")
    hi = num_hidden_layers - 1
    return (min(2, hi), num_hidden_layers // 2, max(0, num_hidden_layers - 3))


class HiddenStateTap:
    """Capture target hidden states immediately before `tap_layers` via forward pre-hooks.

    Clones captured tensors (or projects them immediately through `fc` slices) so in-place residual adds
    (`bigger_bird.runtime.inplace_residual`) cannot overwrite earlier layers' states, and unlike `output_hidden_states=True`,
    only the 3 tapped layers are retained (safe for 128K prefill).
    """

    def __init__(self, model: nn.Module, tap_layers: Optional[Sequence[int]] = None,
                 fc: Optional[nn.Linear] = None, chunk: int = 8192):
        layers = model.model.layers
        self.layers = layers
        self.tap_layers = tuple(tap_layers) if tap_layers is not None else tap_layer_indices(len(layers))
        if len(self.tap_layers) != 3:
            raise ValueError(f"EAGLE-3 expects 3 tapped layers, got {self.tap_layers}")
        self.fc = fc
        self.chunk = chunk
        self._handles: List[torch.utils.hooks.RemovableHandle] = []
        self._captured: Dict[int, torch.Tensor] = {}
        self._projected: Optional[torch.Tensor] = None
        self._seen_slots: set = set()
        self.enabled = True

    def clear(self):
        self._captured.clear()
        self._projected = None
        self._seen_slots.clear()

    def _project_slice(self, h: torch.Tensor, slot: int):
        w = self.fc.weight
        h_dim = h.shape[-1]
        w_slice = w[:, slot * h_dim:(slot + 1) * h_dim]
        b, s, _ = h.shape
        out_dtype = w.dtype
        if slot in self._seen_slots or self._projected is None or self._projected.shape[:2] != (b, s):
            self._projected = torch.zeros(b, s, w.shape[0], device=w.device, dtype=out_dtype)
            self._seen_slots.clear()
        self._seen_slots.add(slot)
        for i in range(0, s, self.chunk):
            part = h[:, i:i + self.chunk].to(device=w.device, dtype=out_dtype)
            self._projected[:, i:i + self.chunk].add_(F.linear(part, w_slice))

    def _make_hook(self, layer_idx: int, slots: List[int]):
        def pre_hook(_module, args, kwargs=None):
            if not self.enabled:
                return
            h = args[0] if args else kwargs["hidden_states"]
            if self.fc is not None:
                for slot in slots:
                    self._project_slice(h.detach(), slot)
            else:
                self._captured[layer_idx] = h.detach().clone()
        return pre_hook

    def install(self):
        if self._handles:
            return self
        by_layer: Dict[int, List[int]] = {}
        for slot, idx in enumerate(self.tap_layers):
            by_layer.setdefault(idx, []).append(slot)
        for idx, slots in by_layer.items():
            # with_kwargs=True works on PyTorch >= 2.0 and supports both positional and keyword hidden_states
            self._handles.append(
                self.layers[idx].register_forward_pre_hook(self._make_hook(idx, slots), with_kwargs=True)
            )
        return self

    def remove(self):
        for h in self._handles:
            h.remove()
        self._handles.clear()

    def __enter__(self):
        self.clear()
        return self.install()

    def __exit__(self, *_exc):
        self.remove()

    def has_data(self) -> bool:
        if self.fc is not None:
            return self._projected is not None
        return all(idx in self._captured for idx in self.tap_layers)

    def get(self, clear: bool = False) -> torch.Tensor:
        """Return tapped hidden states: `[B, S, hidden]` if `fc` was set, else `[B, S, 3 * target_hidden]`."""
        if not self.has_data():
            raise RuntimeError("HiddenStateTap has no captured hidden states")
        if self.fc is not None:
            out = self._projected
        else:
            out = torch.cat([self._captured[idx] for idx in self.tap_layers], dim=-1)
        if clear:
            self.clear()
        return out


class eagle_prefill_tap:
    """Context manager attaching a streaming `HiddenStateTap` to `model._eagle_prefill_tap` for `graph_prefill`
    when `kv_evict=True` (where `TreeDecoder` is constructed after prefill)."""

    def __init__(self, model: nn.Module, eagle: "Eagle3Drafter", tap_layers: Optional[Sequence[int]] = None):
        self.model = model
        self.tap = HiddenStateTap(model, tap_layers=tap_layers, fc=eagle.fc)

    def __enter__(self) -> HiddenStateTap:
        self.tap.clear()
        self.tap.install()
        self.model._eagle_prefill_tap = self.tap
        return self.tap

    def __exit__(self, *_exc):
        self.tap.remove()
        if getattr(self.model, "_eagle_prefill_tap", None) is self.tap:
            delattr(self.model, "_eagle_prefill_tap")


# --------------------------------------------------------------------------------------------- EAGLE-3 draft model
@dataclass
class Eagle3Config:
    hidden_size: int = 4096
    target_hidden_size: Optional[int] = None
    intermediate_size: int = 14336
    num_attention_heads: int = 32
    num_key_value_heads: int = 8
    vocab_size: int = 128256
    draft_vocab_size: Optional[int] = None
    rms_norm_eps: float = 1e-5
    max_position_embeddings: int = 2048
    rope_theta: float = 10000.0
    rope_scaling: Optional[dict] = None
    hidden_act: str = "silu"
    pad_token_id: int = 0

    def __post_init__(self):
        if self.target_hidden_size is None:
            self.target_hidden_size = self.hidden_size
        if self.draft_vocab_size is None:
            self.draft_vocab_size = self.vocab_size

    @classmethod
    def from_dict(cls, d: dict) -> "Eagle3Config":
        fields = {
            "hidden_size", "target_hidden_size", "intermediate_size", "num_attention_heads",
            "num_key_value_heads", "vocab_size", "draft_vocab_size", "rms_norm_eps",
            "max_position_embeddings", "rope_theta", "rope_scaling", "hidden_act", "pad_token_id",
        }
        kw = {k: v for k, v in d.items() if k in fields and v is not None}
        if "num_key_value_heads" not in kw and "num_attention_heads" in kw:
            kw["num_key_value_heads"] = kw["num_attention_heads"]
        return cls(**kw)

    @classmethod
    def from_target_config(cls, target_cfg, draft_vocab_size: Optional[int] = None) -> "Eagle3Config":
        return cls(
            hidden_size=target_cfg.hidden_size,
            target_hidden_size=target_cfg.hidden_size,
            intermediate_size=target_cfg.intermediate_size,
            num_attention_heads=target_cfg.num_attention_heads,
            num_key_value_heads=getattr(target_cfg, "num_key_value_heads", target_cfg.num_attention_heads),
            vocab_size=target_cfg.vocab_size,
            draft_vocab_size=draft_vocab_size if draft_vocab_size is not None else target_cfg.vocab_size,
            rms_norm_eps=getattr(target_cfg, "rms_norm_eps", 1e-5),
            max_position_embeddings=getattr(target_cfg, "max_position_embeddings", 2048),
            rope_theta=float(getattr(target_cfg, "rope_theta", 10000.0)),
            rope_scaling=None,
            hidden_act=getattr(target_cfg, "hidden_act", "silu"),
            pad_token_id=getattr(target_cfg, "pad_token_id", 0) or 0,
        )


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    h = x.shape[-1] // 2
    return torch.cat((-x[..., h:], x[..., :h]), dim=-1)


class Eagle3RMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dt = x.dtype
        xf = x.float()
        var = xf.pow(2).mean(-1, keepdim=True)
        return self.weight * (xf * torch.rsqrt(var + self.variance_epsilon)).to(dt)


class Eagle3Attention(nn.Module):
    """Single-layer EAGLE-3 attention with 2 * hidden_size input (normed embed || normed hidden) and dynamic RoPE."""

    def __init__(self, config: Eagle3Config):
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.head_dim = self.hidden_size // self.num_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.num_key_value_groups = self.num_heads // self.num_key_value_heads
        if self.head_dim * self.num_heads != self.hidden_size:
            raise ValueError(f"hidden_size ({self.hidden_size}) not divisible by num_heads ({self.num_heads})")

        self.q_proj = nn.Linear(self.hidden_size * 2, self.num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(self.hidden_size * 2, self.num_key_value_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(self.hidden_size * 2, self.num_key_value_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, self.hidden_size, bias=False)

        inv_freq = 1.0 / (config.rope_theta ** (torch.arange(0, self.head_dim, 2, dtype=torch.float32) / self.head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def _cos_sin(self, position_ids: torch.Tensor, dtype: torch.dtype) -> Tuple[torch.Tensor, torch.Tensor]:
        pos = position_ids.float()
        inv = self.inv_freq
        rs = self.config.rope_scaling
        if rs is not None:
            st = rs.get("type") or rs.get("rope_type")
            factor = float(rs.get("factor", 1.0))
            if st == "linear":
                pos = pos / factor
            elif st == "dynamic":
                max_pos = int(pos.max().item()) + 1
                if max_pos > self.config.max_position_embeddings:
                    base = self.config.rope_theta * (
                        (factor * max_pos / self.config.max_position_embeddings) - (factor - 1.0)
                    ) ** (self.head_dim / (self.head_dim - 2))
                    inv = 1.0 / (base ** (torch.arange(0, self.head_dim, 2, device=pos.device, dtype=torch.float32)
                                          / self.head_dim))
        freqs = torch.einsum("bs,d->bsd", pos, inv)
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos().unsqueeze(1).to(dtype), emb.sin().unsqueeze(1).to(dtype)

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        past_key_value: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        is_causal: bool = False,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        bsz, q_len, _ = hidden_states.shape
        q = self.q_proj(hidden_states).view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(hidden_states).view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(hidden_states).view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)

        cos, sin = self._cos_sin(position_ids, q.dtype)
        q = (q * cos) + (_rotate_half(q) * sin)
        k = (k * cos) + (_rotate_half(k) * sin)

        if past_key_value is not None:
            k = torch.cat((past_key_value[0], k), dim=2)
            v = torch.cat((past_key_value[1], v), dim=2)
        present = (k, v)

        if self.num_key_value_groups > 1:
            k_att = k.repeat_interleave(self.num_key_value_groups, dim=1)
            v_att = v.repeat_interleave(self.num_key_value_groups, dim=1)
        else:
            k_att, v_att = k, v

        out = F.scaled_dot_product_attention(
            q, k_att, v_att,
            attn_mask=attention_mask,
            is_causal=is_causal and attention_mask is None,
            scale=1.0 / math.sqrt(self.head_dim),
        )
        out = out.transpose(1, 2).contiguous().view(bsz, q_len, self.hidden_size)
        return self.o_proj(out), present


class Eagle3MLP(nn.Module):
    def __init__(self, config: Eagle3Config):
        super().__init__()
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)
        if config.hidden_act != "silu":
            raise ValueError(f"Unsupported hidden_act {config.hidden_act!r}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[1] > 8192:
            return torch.cat([
                self.down_proj(F.silu(self.gate_proj(x[:, i:i + 8192])) * self.up_proj(x[:, i:i + 8192]))
                for i in range(0, x.shape[1], 8192)
            ], dim=1)
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Eagle3DecoderLayer(nn.Module):
    """Matches SafeAILab/EAGLE `LlamaDecoderLayeremb`."""

    def __init__(self, config: Eagle3Config):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.self_attn = Eagle3Attention(config)
        self.mlp = Eagle3MLP(config)
        self.hidden_norm = Eagle3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.input_layernorm = Eagle3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = Eagle3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(
        self,
        input_emb: torch.Tensor,
        hidden_states: torch.Tensor,
        position_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        past_key_value: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        is_causal: bool = False,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        residual = hidden_states
        h = self.hidden_norm(hidden_states)
        e = self.input_layernorm(input_emb)
        cat_in = torch.cat((e, h), dim=-1)
        attn_out, present = self.self_attn(
            cat_in, position_ids=position_ids, attention_mask=attention_mask,
            past_key_value=past_key_value, is_causal=is_causal,
        )
        hidden_states = residual + attn_out
        residual = hidden_states
        hidden_states = residual + self.mlp(self.post_attention_layernorm(hidden_states))
        return hidden_states, present


class Eagle3Drafter(nn.Module):
    """Pretrained EAGLE-3 draft head + dynamic draft-tree builder (CPU & GPU).

    State dict keys match HF `yuhuili/EAGLE3-DeepSeek-R1-Distill-LLaMA-8B` (`pytorch_model.bin` or `model.safetensors`):
      fc.weight, midlayer.{hidden_norm,input_layernorm,post_attention_layernorm,self_attn.*,mlp.*}.weight,
      norm.weight, lm_head.weight, d2t, t2d.
    Token embeddings are shared from the target model (zero extra weight memory).
    """

    def __init__(self, config: Eagle3Config, embed_tokens: Optional[nn.Embedding] = None,
                 max_kv_len: Optional[int] = None):
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.target_hidden_size = config.target_hidden_size
        self.vocab_size = config.vocab_size
        self.draft_vocab_size = config.draft_vocab_size
        self.max_kv_len = max_kv_len

        self.fc = nn.Linear(self.target_hidden_size * 3, self.hidden_size, bias=False)
        self.midlayer = Eagle3DecoderLayer(config)
        self.norm = Eagle3RMSNorm(self.hidden_size, eps=config.rms_norm_eps)
        self.lm_head = nn.Linear(self.hidden_size, self.draft_vocab_size, bias=False)

        self.register_buffer("d2t", torch.zeros(self.draft_vocab_size, dtype=torch.long))
        self.register_buffer("t2d", torch.zeros(self.vocab_size, dtype=torch.bool))

        # Shared reference to the target's embedding table. Bypass nn.Module registration so it stays out of
        # state_dict / load_state_dict and is not moved or cast by `.to()` on the drafter.
        object.__setattr__(self, "_shared_embed", embed_tokens)
        self.stable_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
        self.last_hidden: Optional[torch.Tensor] = None
        self.pos_len: int = 0

    def bind_embeddings(self, embed_tokens: nn.Embedding):
        object.__setattr__(self, "_shared_embed", embed_tokens)

    @property
    def device(self) -> torch.device:
        return self.fc.weight.device

    @property
    def dtype(self) -> torch.dtype:
        return self.fc.weight.dtype

    def _embed(self, input_ids: torch.Tensor) -> torch.Tensor:
        if self._shared_embed is None:
            raise RuntimeError("Eagle3Drafter has no bound target embed_tokens (call bind_embeddings)")
        emb = self._shared_embed(input_ids.to(self._shared_embed.weight.device))
        return emb.to(device=self.device, dtype=self.dtype)

    def map_draft_to_target(self, draft_ids: torch.Tensor) -> torch.Tensor:
        """Map draft-vocab token ids to target-vocab token ids via EAGLE-3's additive `d2t` offset buffer."""
        if self.vocab_size == self.draft_vocab_size:
            return draft_ids
        return draft_ids + self.d2t[draft_ids]

    def reset_kv(self):
        self.stable_kv = None
        self.last_hidden = None
        self.pos_len = 0

    def rewind(self, n: int):
        """Drop the last `n` committed positions from the drafter's stable KV cache."""
        if n <= 0:
            return
        self.pos_len = max(0, self.pos_len - n)
        if self.stable_kv is not None:
            keep = max(0, self.stable_kv[0].shape[2] - n)
            if keep == 0:
                self.stable_kv = None
            else:
                self.stable_kv = (self.stable_kv[0][:, :, :keep].contiguous(),
                                  self.stable_kv[1][:, :, :keep].contiguous())
        self.last_hidden = None

    def _trim_kv(self, kv: Tuple[torch.Tensor, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.max_kv_len is not None and kv[0].shape[2] > self.max_kv_len:
            k = kv[0][:, :, -self.max_kv_len:].contiguous()
            v = kv[1][:, :, -self.max_kv_len:].contiguous()
            return (k, v)
        return kv

    def forward_layer(
        self,
        hidden_states: torch.Tensor,
        input_ids: torch.Tensor,
        position_ids: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        past_key_value: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        is_target_hidden: bool = False,
        is_causal: bool = False,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """Run `fc` (if raw 3-layer target hidden states) + `midlayer`."""
        h = hidden_states.to(device=self.device, dtype=self.dtype)
        if is_target_hidden or h.shape[-1] == self.target_hidden_size * 3:
            if h.shape[1] > 8192:
                h = torch.cat([self.fc(h[:, i:i + 8192]) for i in range(0, h.shape[1], 8192)], dim=1)
            else:
                h = self.fc(h)
        emb = self._embed(input_ids)
        seq_len = h.shape[1]
        if position_ids is None:
            past_len = self.pos_len if past_key_value is not None else 0
            position_ids = torch.arange(past_len, past_len + seq_len, device=self.device, dtype=torch.long)[None]
        else:
            position_ids = position_ids.to(device=self.device, dtype=torch.long).view(1, seq_len)
        return self.midlayer(
            input_emb=emb, hidden_states=h, position_ids=position_ids,
            attention_mask=attention_mask, past_key_value=past_key_value, is_causal=is_causal,
        )

    @torch.inference_mode()
    def prefill(self, target_hidden: torch.Tensor, shifted_ids: torch.Tensor) -> torch.Tensor:
        """Initialize the drafter KV cache from a prompt's tapped hidden states and shifted token ids.

        Args:
            target_hidden: `[1, N, 3 * target_hidden]` (raw tapped) or `[1, N, hidden]` (already projected by `fc`).
            shifted_ids: `[1, N]` = `cat([prompt_ids[:, 1:], [[first_token]]], dim=1)`.
        Returns:
            `last_hidden` of shape `[1, hidden]`, ready to draft children of `first_token`.
        """
        self.reset_kv()
        n = shifted_ids.shape[1]
        if n == 0:
            raise ValueError("shifted_ids must be non-empty")
        pos = torch.arange(0, n, device=self.device, dtype=torch.long)[None]
        is_raw = target_hidden.shape[-1] == self.target_hidden_size * 3
        out_h, kv = self.forward_layer(
            target_hidden, shifted_ids, position_ids=pos, past_key_value=None,
            is_target_hidden=is_raw, is_causal=True,
        )
        self.stable_kv = self._trim_kv(kv)
        self.pos_len = n
        self.last_hidden = out_h[:, -1]  # [1, hidden]
        return self.last_hidden

    @torch.inference_mode()
    def advance(self, accepted_hidden: torch.Tensor, next_ids: torch.Tensor) -> torch.Tensor:
        """Advance the drafter's `stable_kv` by the `k` accepted target hidden states and their shifted next tokens.

        Args:
            accepted_hidden: `[1, k, 3 * target_hidden]` (or `[1, k, hidden]`), tapped states of `[root, acc_1, ..., acc_{k-1}]`.
            next_ids: `[1, k]`, tokens `[acc_1, ..., acc_{k-1}, bonus_token]`.
        Returns:
            `last_hidden` of shape `[1, hidden]`, ready to draft children of `bonus_token`.
        """
        k = next_ids.shape[1]
        if k == 0:
            raise ValueError("next_ids must be non-empty")
        pos = torch.arange(self.pos_len, self.pos_len + k, device=self.device, dtype=torch.long)[None]
        past_len = 0 if self.stable_kv is None else self.stable_kv[0].shape[2]
        mask = None
        if k > 1:
            # Boolean mask [1, 1, k, past_len + k]: all past tokens + causal within the k new tokens
            causal = torch.tril(torch.ones(k, k, device=self.device, dtype=torch.bool))
            if past_len > 0:
                mask = torch.cat((torch.ones(k, past_len, device=self.device, dtype=torch.bool), causal), dim=1)
            else:
                mask = causal
            mask = mask[None, None]
        is_raw = accepted_hidden.shape[-1] == self.target_hidden_size * 3
        out_h, kv = self.forward_layer(
            accepted_hidden, next_ids, position_ids=pos, attention_mask=mask,
            past_key_value=self.stable_kv, is_target_hidden=is_raw, is_causal=(k == 1 and past_len == 0),
        )
        self.stable_kv = self._trim_kv(kv)
        self.pos_len += k
        self.last_hidden = out_h[:, -1]
        return self.last_hidden

    @torch.inference_mode()
    def draft_tree(
        self,
        root_token: int,
        total_tokens: int = 16,
        depth: int = 5,
        top_k: int = 8,
    ) -> Tuple[List[int], List[int]]:
        """Expand an EAGLE-3 dynamic draft tree from `self.last_hidden` and `self.stable_kv`.

        Matches SafeAILab/EAGLE `cnets.py::Model.topK_genrate`:
          - Depth 1: top-`top_k` tokens from `lm_head(norm(last_hidden))`.
          - Depths 2..depth: `depth - 1` (or `depth` if total_tokens requires it) autoregressive tree-beam steps
            of width `top_k`, accumulating log-probabilities and extending a scratch KV cache past `stable_kv`.
          - Prunes to the top `total_tokens` nodes (excluding root) with guaranteed ancestor closure and
            topological ordering (`parent[t] < t`).

        Returns:
            `(tokens, parents)` where `tokens[0] == root_token`, `parents[0] == -1`,
            `len(tokens) <= total_tokens + 1`, and for `t >= 1`, `0 <= parents[t] < t`.
        """
        if self.last_hidden is None or total_tokens <= 0 or depth <= 0:
            return [int(root_token)], [-1]

        k = min(top_k, self.draft_vocab_size)
        dev = self.device
        logits0 = self.lm_head(self.norm(self.last_hidden)).float()  # [1, draft_vocab]
        logp0 = F.log_softmax(logits0, dim=-1)[0]                    # [draft_vocab]
        top0 = torch.topk(logp0, k, dim=-1)
        scores = torch.minimum(top0.values, torch.zeros_like(top0.values))  # [k], <= 0
        toks0 = self.map_draft_to_target(top0.indices)               # [k]

        cand_tokens: List[torch.Tensor] = [toks0]
        cand_scores: List[torch.Tensor] = [scores]
        cand_parents: List[torch.Tensor] = [torch.full((k,), -1, dtype=torch.long, device=dev)]
        cand_levels: List[torch.Tensor] = [torch.ones(k, dtype=torch.long, device=dev)]

        beam_flat_idx = torch.arange(k, dtype=torch.long, device=dev)
        flat_offset = k

        # Rollout depths 2..depth (depth - 1 extra draft forward passes, producing paths up to length `depth`)
        if depth > 1:
            kv = self.stable_kv
            past_len = 0 if kv is None else kv[0].shape[2]
            input_hidden = self.last_hidden.unsqueeze(1).expand(1, k, -1).contiguous()  # [1, k, H]
            input_ids = toks0.unsqueeze(0)                                               # [1, k]
            eye_k = torch.eye(k, device=dev, dtype=torch.bool)
            tree_mask = eye_k                                                            # [k, k]
            prefix_mask = torch.ones(k, past_len, device=dev, dtype=torch.bool) if past_len > 0 else None
            cur_pos = self.pos_len

            for step in range(depth - 1):
                pos = torch.full((1, k), cur_pos + step, device=dev, dtype=torch.long)
                full_mask = torch.cat((prefix_mask, tree_mask), dim=1) if prefix_mask is not None else tree_mask
                out_h, kv = self.forward_layer(
                    input_hidden, input_ids, position_ids=pos,
                    attention_mask=full_mask[None, None], past_key_value=kv, is_target_hidden=False,
                )
                logits = self.lm_head(self.norm(out_h[0])).float()          # [k, draft_vocab]
                logp = F.log_softmax(logits, dim=-1)
                top = torch.topk(logp, k, dim=-1)
                step_logp = torch.minimum(top.values, torch.zeros_like(top.values))  # [k, k]
                step_toks = self.map_draft_to_target(top.indices)           # [k, k]
                cu_scores = step_logp + scores[:, None]                     # [k, k]

                cand_tokens.append(step_toks.reshape(-1))
                cand_scores.append(cu_scores.reshape(-1))
                cand_parents.append(beam_flat_idx[:, None].expand(k, k).reshape(-1))
                cand_levels.append(torch.full((k * k,), step + 2, dtype=torch.long, device=dev))

                if step + 1 < depth - 1:
                    best = torch.topk(cu_scores.reshape(-1), k, dim=-1)
                    best_idx = best.indices
                    scores = best.values
                    out_ids = best_idx // k
                    input_hidden = out_h[:, out_ids]
                    input_ids = step_toks.reshape(-1)[best_idx].unsqueeze(0)
                    beam_flat_idx = flat_offset + best_idx
                    tree_mask = torch.cat((tree_mask[out_ids], eye_k), dim=1)
                flat_offset += k * k

        all_tokens = torch.cat(cand_tokens, dim=0)
        all_scores = torch.cat(cand_scores, dim=0)
        all_parents = torch.cat(cand_parents, dim=0)
        all_levels = torch.cat(cand_levels, dim=0)

        keep_n = min(total_tokens, all_tokens.numel())
        # Tiny level penalty breaks exact ties (e.g. logp == 0) in favour of parents so selected set is ancestor-closed.
        rank_scores = all_scores - 1e-6 * all_levels.float()
        sel_idx = torch.topk(rank_scores, keep_n, dim=0).indices
        sel_idx = torch.sort(sel_idx).values

        sel_list = sel_idx.tolist()
        pos_of = {flat_i: node_i + 1 for node_i, flat_i in enumerate(sel_list)}
        toks_out = [int(root_token)]
        parents_out = [-1]
        tok_vals = all_tokens[sel_idx].tolist()
        par_vals = all_parents[sel_idx].tolist()
        for t_val, p_flat in zip(tok_vals, par_vals):
            if p_flat == -1:
                parents_out.append(0)
            else:
                if p_flat not in pos_of:
                    # Safety guard: should never happen due to non-positive logp + level tie-break
                    continue
                parents_out.append(pos_of[p_flat])
            toks_out.append(int(t_val))
        return toks_out, parents_out

    @classmethod
    def from_pretrained(
        cls,
        path_or_repo: str,
        embed_tokens: Optional[nn.Embedding] = None,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
        max_kv_len: Optional[int] = None,
    ) -> "Eagle3Drafter":
        """Load an EAGLE-3 drafter from a local directory or Hugging Face repo id (e.g.
        `yuhuili/EAGLE3-DeepSeek-R1-Distill-LLaMA-8B`). Supports `pytorch_model.bin` and `model.safetensors`."""
        p = Path(path_or_repo)
        if p.is_dir():
            cfg_path = p / "config.json"
            bin_path = p / "pytorch_model.bin"
            st_path = p / "model.safetensors"
            if bin_path.exists():
                weight_path, is_st = str(bin_path), False
            elif st_path.exists():
                weight_path, is_st = str(st_path), True
            else:
                raise FileNotFoundError(f"No pytorch_model.bin or model.safetensors in {path_or_repo}")
        else:
            from huggingface_hub import hf_hub_download
            cfg_path = Path(hf_hub_download(path_or_repo, "config.json"))
            try:
                weight_path, is_st = hf_hub_download(path_or_repo, "pytorch_model.bin"), False
            except Exception:
                weight_path, is_st = hf_hub_download(path_or_repo, "model.safetensors"), True

        cfg = Eagle3Config.from_dict(json.loads(cfg_path.read_text()))
        model = cls(cfg, embed_tokens=embed_tokens, max_kv_len=max_kv_len)

        if is_st:
            from safetensors.torch import load_file
            sd = load_file(weight_path, device="cpu")
        else:
            sd = torch.load(weight_path, map_location="cpu", weights_only=True)

        # Checkpoint may omit embed_tokens (shared from target) and may omit d2t/t2d when vocab_size == draft_vocab_size
        sd_clean = {k: v for k, v in sd.items() if not k.startswith("embed_tokens.")}
        missing, unexpected = model.load_state_dict(sd_clean, strict=False)
        allowed_missing = {"d2t", "t2d"} if cfg.vocab_size == cfg.draft_vocab_size else set()
        bad_missing = [k for k in missing if k not in allowed_missing]
        if bad_missing:
            raise RuntimeError(f"Missing EAGLE-3 weights: {bad_missing}")
        if unexpected:
            raise RuntimeError(f"Unexpected EAGLE-3 weights: {unexpected}")

        if dtype is not None:
            # Keep integer/bool buffers (d2t, t2d) in their exact dtypes while casting float weights
            model.to(dtype=dtype)
        if device is not None:
            model.to(device=device)
        return model.eval()


# --------------------------------------------------------------------------------------------- hybrid tree & mask
def default_tr_template(size: int = 15) -> List[Tuple[int, int]]:
    """Static Token Recycling template matching `tree_decode.default_template` (no Triton import)."""
    p = [0.48, 0.12, 0.05, 0.03, 0.02, 0.015, 0.01, 0.008]
    return tr_template(p, size)


def tree_metadata(parents: Sequence[int]) -> Tuple[List[int], List[int], torch.Tensor]:
    """Compute `(depths, anc_bits_signed_int64, anc_bool_mask [T, T])` for a topological tree (`parents[0] == -1`)."""
    t_len = len(parents)
    if t_len == 0 or parents[0] != -1:
        raise ValueError("parents must be non-empty with parents[0] == -1")
    if t_len > 64:
        raise ValueError(f"tree has {t_len} nodes; at most 64 supported (64-bit ancestor masks)")
    depths = [0] * t_len
    anc_u64 = [1] * t_len
    mask = torch.zeros(t_len, t_len, dtype=torch.bool)
    mask[0, 0] = True
    for i in range(1, t_len):
        p = int(parents[i])
        if not (0 <= p < i):
            raise ValueError(f"invalid topological parent parents[{i}] = {p}")
        depths[i] = depths[p] + 1
        anc_u64[i] = anc_u64[p] | (1 << i)
        mask[i] = mask[p]
        mask[i, i] = True
    anc_i64 = [a - (1 << 64) if a >= (1 << 63) else a for a in anc_u64]
    return depths, anc_i64, mask


def build_hybrid_tree(
    root: int,
    eagle_tree: Optional[Tuple[Sequence[int], Sequence[int]]] = None,
    tr_table: Optional[Dict[int, Sequence[int]]] = None,
    tr_tmpl: Optional[Sequence[Tuple[int, int]]] = None,
    pld_chain: Optional[Sequence[int]] = None,
    max_nodes: int = 64,
    max_depth: Optional[int] = None,
    eagle_budget: Optional[int] = None,
) -> Tuple[List[int], List[int], List[str]]:
    """Merge EAGLE-3, Token Recycling, and Prompt Lookup drafts into one deduplicated topological trie.

    Nodes are added with deduplication per `(parent_node, token)` so shared prefixes across drafters reuse slots
    rather than duplicating them. To guarantee that a weak EAGLE draft never crowds out the proven model-free
    branches, Token Recycling and Prompt Lookup branches are given dedicated slots when `eagle_budget` is set
    (or via `max_nodes` cap).

    Returns:
        `(tokens, parents, sources)` where `tokens[0] == root`, `parents[0] == -1`, `sources[0] == "root"`,
        and `sources[i]` is the first drafter that inserted node `i` (`"eagle"`, `"tr"`, or `"pld"`).
    """
    if max_nodes < 1 or max_nodes > 64:
        raise ValueError(f"max_nodes must be in [1, 64], got {max_nodes}")

    toks: List[int] = [int(root)]
    parents: List[int] = [-1]
    depths: List[int] = [0]
    sources: List[str] = ["root"]
    child: Dict[Tuple[int, int], int] = {}

    def add(par: int, tok: int, src: str, limit: int) -> Optional[int]:
        if tok < 0:
            return None
        if max_depth is not None and depths[par] + 1 > max_depth:
            return None
        key = (par, int(tok))
        if key in child:
            return child[key]
        if len(toks) >= limit:
            return None
        idx = len(toks)
        child[key] = idx
        toks.append(int(tok))
        parents.append(par)
        depths.append(depths[par] + 1)
        sources.append(src)
        return idx

    # 1) EAGLE-3 dynamic subtree (bounded by eagle_budget if given so TR + PLD always retain room)
    if eagle_tree is not None:
        e_toks, e_pars = eagle_tree
        e_limit = min(max_nodes, 1 + eagle_budget) if eagle_budget is not None else max_nodes
        e_map: List[Optional[int]] = [0]
        for i in range(1, len(e_toks)):
            ep = int(e_pars[i])
            pn = e_map[ep] if 0 <= ep < len(e_map) else None
            if pn is None:
                e_map.append(None)
            else:
                e_map.append(add(pn, int(e_toks[i]), "eagle", e_limit))

    # 2) Prompt-lookup chain from root (longest suffix match continuation)
    if pld_chain:
        node: Optional[int] = 0
        for t in pld_chain:
            if node is None:
                break
            node = add(node, int(t), "pld", max_nodes)

    # 3) Token Recycling static template expansion from root
    if tr_table is not None and tr_tmpl:
        where: List[Optional[int]] = []
        for p, r in tr_tmpl:
            pn = 0 if p == -1 else where[p]
            if pn is None:
                where.append(None)
                continue
            cand = tr_table.get(toks[pn])
            if cand is not None and r < len(cand):
                where.append(add(pn, int(cand[r]), "tr", max_nodes))
            else:
                where.append(None)

    return toks, parents, sources


def verify_accept_greedy(toks: Sequence[int], parents: Sequence[int], pred: Sequence[int]) -> List[int]:
    """Exact greedy tree acceptance matching `tree_kernels._accept` (deepest valid path, ties to smaller index).

    Returns `path` = list of accepted tree node indices starting with 0 (the root). The emitted tokens are
    `[toks[c] for c in path[1:]] + [pred[path[-1]]]`.
    """
    t_len = len(toks)
    best = [0] * t_len
    for i in range(t_len - 1, -1, -1):
        pi = pred[i]
        b = 0
        for c in range(i + 1, t_len):
            if parents[c] == i and toks[c] == pi and best[c] + 1 > b:
                b = best[c] + 1
        best[i] = b
    path = [0]
    node = 0
    while True:
        pi = pred[node]
        best_c, best_d = -1, -1
        for c in range(node + 1, t_len):
            if parents[c] == node and toks[c] == pi and best[c] > best_d:
                best_d = best[c]
                best_c = c
        if best_c < 0:
            break
        path.append(best_c)
        node = best_c
    return path


# --------------------------------------------------------------------------------------------- CPU/GPU HF verifier
@torch.inference_mode()
def hybrid_tree_generate(
    model: nn.Module,
    input_ids: torch.Tensor,
    max_new: int,
    *,
    eagle: Optional[Eagle3Drafter] = None,
    eagle_tokens: int = 16,
    eagle_depth: int = 5,
    eagle_top_k: int = 8,
    tr_size: int = 15,
    pld_len: int = 8,
    max_nodes: int = 40,
    eos: Sequence[int] = (),
    tr_table: Optional[Dict[int, List[int]]] = None,
    ktop: int = 8,
) -> dict:
    """Lossless greedy speculative decoding over an HF Llama model (CPU or GPU) with EAGLE-3 / TR / PLD.

    Matches `spec_hf_eval.run_prompt` verification semantics and `TreeDecoder` greedy acceptance.
    Returns a dict with `tokens`, `steps`, `tokens_per_step`, `accepted_by_source`, and `tr_table`.
    """
    from transformers import DynamicCache

    dev = next(model.parameters()).device
    ids = input_ids.to(dev)
    if ids.ndim == 1:
        ids = ids.unsqueeze(0)
    prompt_len = ids.shape[1]
    eos_set = set(int(x) for x in eos)

    A: Dict[int, List[int]] = tr_table if tr_table is not None else {}
    tmpl = default_tr_template(tr_size) if tr_size > 0 else []
    ix = Index(8)
    for t in ids[0].tolist():
        ix.append(t)

    cache = DynamicCache(config=model.config)
    tap = HiddenStateTap(model, fc=eagle.fc if eagle is not None else None) if eagle is not None else None

    # Prefill full prompt [0 .. prompt_len - 1] to get first generated token g0 and prompt tapped hidden states.
    if tap is not None:
        with tap:
            out = model(input_ids=ids, past_key_values=cache, use_cache=True, logits_to_keep=1)
            prefill_h = tap.get(clear=True)
    else:
        out = model(input_ids=ids, past_key_values=cache, use_cache=True, logits_to_keep=1)
        prefill_h = None

    logits0 = out.logits[0, -1].float()
    top0 = logits0.topk(min(ktop, logits0.shape[-1]), -1).indices.tolist()
    first_tok = top0[0]
    A[int(ids[0, -1])] = top0
    ix.append(first_tok)

    emitted = [first_tok]
    if max_new <= 1 or first_tok in eos_set:
        return {
            "tokens": emitted[:max_new],
            "steps": 0,
            "decode_tokens": 0,
            "tokens_per_step": 0.0,
            "accepted_by_source": {"eagle": 0, "tr": 0, "pld": 0},
            "tr_table": A,
        }

    if eagle is not None:
        shifted = torch.cat((ids[:, 1:], torch.tensor([[first_tok]], device=dev, dtype=torch.long)), dim=1)
        eagle.prefill(prefill_h, shifted)
        del prefill_h

    # Keep a dedicated decode-time raw tap (T <= 64, tiny memory)
    decode_tap = HiddenStateTap(model) if eagle is not None else None
    cache_len = cache.layers[0].keys.shape[2]
    pos_len = prompt_len
    root = first_tok
    steps = 0
    verified_emitted = 0
    acc_by_src = {"eagle": 0, "tr": 0, "pld": 0}
    avg_nodes_sum = 0

    try:
        if decode_tap is not None:
            decode_tap.install()
        while len(emitted) < max_new:
            e_tree = None
            if eagle is not None:
                e_tree = eagle.draft_tree(root, total_tokens=eagle_tokens, depth=eagle_depth, top_k=eagle_top_k)
            chain = draft_pld(ix, pld_len) if pld_len > 0 else []
            # Reserve room for TR + PLD when combining with EAGLE so hybrid never degrades below TR + PLD
            e_budget = eagle_tokens if (tr_size > 0 or pld_len > 0) else (max_nodes - 1)
            toks, parents, sources = build_hybrid_tree(
                root,
                eagle_tree=e_tree,
                tr_table=A if tr_size > 0 else None,
                tr_tmpl=tmpl,
                pld_chain=chain,
                max_nodes=max_nodes,
                eagle_budget=e_budget,
            )
            T = len(toks)
            avg_nodes_sum += T
            depths, _, anc_mask = tree_metadata(parents)
            mask = torch.cat((torch.ones(T, cache_len, dtype=torch.bool), anc_mask), dim=1)[None, None].to(dev)
            pos = torch.tensor([[pos_len + d for d in depths]], device=dev, dtype=torch.long)

            if decode_tap is not None:
                decode_tap.clear()
            out = model(
                input_ids=torch.tensor([toks], device=dev, dtype=torch.long),
                position_ids=pos,
                attention_mask=mask,
                past_key_values=cache,
                use_cache=True,
            )
            step_h = decode_tap.get(clear=True) if decode_tap is not None else None
            logits = out.logits[0].float()
            k_eff = min(ktop, logits.shape[-1])
            top = logits.topk(k_eff, -1).indices.tolist()
            pred = [row[0] for row in top]
            for i in range(T):
                A[toks[i]] = top[i]

            path = verify_accept_greedy(toks, parents, pred)
            for c in path[1:]:
                src = sources[c]
                if src in acc_by_src:
                    acc_by_src[src] += 1
            new = [toks[c] for c in path[1:]] + [pred[path[-1]]]

            # Compact target KV cache to keep prefix [0..cache_len) + accepted tree slots (handles kv_evict too)
            keep = torch.tensor(list(range(cache_len)) + [cache_len + c for c in path], device=dev, dtype=torch.long)
            for layer in cache.layers:
                layer.keys = layer.keys.index_select(2, keep)
                layer.values = layer.values.index_select(2, keep)
            cache_len += len(path)
            pos_len += len(path)
            steps += 1
            verified_emitted += len(new)

            for t in new:
                ix.append(t)
            emitted.extend(new)
            root = new[-1]

            if eagle is not None and len(emitted) < max_new and not eos_set.intersection(new):
                path_idx = torch.tensor(path, device=dev, dtype=torch.long)
                acc_h = step_h[:, path_idx, :]
                acc_next = torch.tensor([new], device=dev, dtype=torch.long)
                eagle.advance(acc_h, acc_next)

            if eos_set.intersection(new):
                stop_i = next(i for i, t in enumerate(emitted) if t in eos_set) + 1
                emitted = emitted[:stop_i]
                break
    finally:
        if decode_tap is not None:
            decode_tap.remove()

    emitted = emitted[:max_new]
    decode_tokens = max(0, len(emitted) - 1)
    return {
        "tokens": emitted,
        "steps": steps,
        "decode_tokens": decode_tokens,
        "tokens_per_step": verified_emitted / steps if steps else 0.0,
        "avg_tree_nodes": avg_nodes_sum / steps if steps else 0.0,
        "accepted_by_source": acc_by_src,
        "tr_table": A,
    }
