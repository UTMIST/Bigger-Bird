"""CUDA-graph decode with landmark sparse attention over the TurboKV cache (for exp_21_kascade/eval_facts.py --landmark).

`LandmarkDecoder` is bigger_bird.attention.graph_decode.StaticDecoder with the compressed cache plus per-layer fp8 chunk summaries:
after `load` it summarizes the prompt's codes, and each graph step refreshes the summary of the chunk holding the new
token (one tiny kernel per layer) before bigger_bird/kernels/turbo_decode.turbo_decode_landmark attends. Rewinds need no extra
work: the open chunk is always in the window and is re-summarized on the next step.

`landmark_prefill` mirrors graph_decode._turbo_prefill (codes staged on the CPU above 256K tokens, decoder rebuilt per
long prompt) and returns the same (decoder, prefill output, prefill seconds).
"""
import time

import torch

from bigger_bird.kernels.turbo_decode import landmark_summarize, turbo_decode_landmark
from bigger_bird.attention import graph_decode
from bigger_bird.attention.graph_decode import StaticDecoder
from bigger_bird.attention.turbo_kv import TurboKVCache, landmark_config


class LandmarkDecoder(StaticDecoder):
    def __init__(self, model, capacity, turbo, landmark):
        super().__init__(model, capacity, turbo=turbo)
        self.lm = landmark_config(landmark)
        nc = -(-capacity // self.lm["C"])
        dev = self.kc[0].device
        self.mk = [torch.zeros(self.hk, nc, self.d, device=dev, dtype=torch.uint8) for _ in self.layers]
        self.mv = [torch.zeros_like(x) for x in self.mk]

    @torch.inference_mode()
    def load(self, cache, prompt_len, first_token):
        super().load(cache, prompt_len, first_token)
        m = int(self.length)
        for i in range(len(self.layers)):
            landmark_summarize(self.kc[i], self.kn[i], self.vc[i], self.vn[i], self.mk[i], self.mv[i],
                               self.turbo.c_list, self.lm["C"], lo=0, hi=m)

    def attention(self, i, attn, q):
        lm = self.lm
        landmark_summarize(self.kc[i], self.kn[i], self.vc[i], self.vn[i], self.mk[i], self.mv[i], self.turbo.c_list,
                           lm["C"], n=self.length)
        return turbo_decode_landmark(q, self.kc[i], self.kn[i], self.vc[i], self.vn[i], self.mk[i], self.mv[i],
                                     self.turbo.c_list, self.turbo.rot, scale=attn.scaling, C=lm["C"],
                                     budget=lm["budget"], sink=lm["sink"], window=lm["window"], tail=lm["tail"],
                                     n=self.length)


@torch.inference_mode()
def landmark_prefill(model, input_ids, max_new, landmark, bits=4, uniform=True, position_offset=0,
                     stage_above=262144):
    """Eager prefill into a TurboKVCache, then a fresh LandmarkDecoder (see the module doc)."""
    n = input_ids.shape[1]
    graph_decode._DECODERS.clear()
    torch.cuda.empty_cache()
    cache = TurboKVCache(model, n + max_new + 8, bits, stage_on_cpu=n > stage_above, uniform=uniform)
    pos = torch.arange(position_offset, position_offset + n, device=input_ids.device)[None]
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    out = model(input_ids=input_ids, position_ids=pos, past_key_values=cache, use_cache=True, logits_to_keep=1)
    torch.cuda.synchronize()
    prefill_s = time.perf_counter() - t0
    dec = LandmarkDecoder(model, n + max_new + 8, cache.layers[0].q, landmark)
    dec.load(cache, position_offset + n, out.logits[0, -1].argmax().item())
    del cache
    return dec, out, prefill_s
