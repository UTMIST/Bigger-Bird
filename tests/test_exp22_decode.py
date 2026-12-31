"""exp 22 fused / tree-speculative decode vs the stock graph decode step (tiny random Llama, CUDA only).

Both new decoders must reproduce greedy decoding: every token they emit must be the argmax of the stock step on the
same context, or tie with it to within BF16 rounding (they sum in a different order)."""
import pytest
import torch

from tests.test_rd_attention_gqa import DEV, tiny_llama

pytestmark = pytest.mark.skipif(DEV != "cuda", reason="Triton kernels need CUDA")
N = 600


def filled(model, cls, **kw):
    torch.manual_seed(3)
    dec = cls(model, N + 256, **kw)
    with torch.inference_mode():
        for k, v in zip(dec.k, dec.v):
            k[:, :N].normal_()
            v[:, :N].normal_()
        dec.length.fill_(N)
        dec.position.fill_(N)
        dec.step_i.zero_()
        dec.feed(7)
    return dec


def stock_logits(model, dec):
    """Logits of the stock (HF-module) step at dec's state, without advancing it."""
    cap = {}
    hook = model.model.norm.register_forward_hook(lambda m, i, o: cap.setdefault("h", o.clone()))
    saved = dec._state()
    dec.step()
    dec._restore(saved)
    hook.remove()
    return model.lm_head(cap["h"])[0, -1].float()


def assert_greedy(model, tokens):
    """Teacher-force the stock decoder along `tokens`; each must be its argmax or a BF16 near-tie."""
    from bigger_bird.attention.graph_decode import StaticDecoder
    ref = filled(model, StaticDecoder)
    with torch.inference_mode():
        for i, t in enumerate(tokens):
            lg = stock_logits(model, ref)
            gap = float(lg.max() - lg[t])
            assert gap <= 4 * torch.finfo(torch.bfloat16).eps * float(lg.abs().max()), (i, t, int(lg.argmax()), gap)
            ref.step()
            ref.feed(t)


def test_fused_decoder_is_greedy():
    from experiments.exp_22_decode_speed.fused_decode import FusedDecoder
    model = tiny_llama()
    dec = filled(model, FusedDecoder)
    with torch.inference_mode():
        dec.capture()
        dec.run(24)
    assert_greedy(model, dec.generated())


@pytest.mark.parametrize("fp8", [False, True])
def test_tree_decoder_is_greedy(fp8):
    from experiments.exp_22_decode_speed.tree_decode import TreeDecoder, default_template
    model = tiny_llama()
    if fp8:
        from bigger_bird.runtime.fp8 import install_fp8
        install_fp8(model)
    dec = filled(model, TreeDecoder, tree=default_template(7), pld=4)
    with torch.inference_mode():
        toks, steps = dec.generate(40, block=2)
    assert len(toks) >= 40 and steps <= len(toks)
    assert_greedy(model, toks[:40])


@pytest.mark.parametrize("kind", ["stock", "fused", "tree", "tree_eagle3"])
def test_graph_generate_hook_matches_hf_generate(kind):
    """bigger_bird.attention.graph_decode.set_decoder_class: prefill + graph decode equals HF greedy generate."""
    from bigger_bird.attention import graph_decode as gd
    from experiments.exp_22_decode_speed.eagle3 import Eagle3Config, Eagle3Drafter
    from experiments.exp_22_decode_speed.fused_decode import FusedDecoder
    from experiments.exp_22_decode_speed.tree_decode import TreeDecoder, default_template
    model = tiny_llama()
    torch.manual_seed(5)
    ids = torch.randint(0, 512, (1, 300), device=DEV)
    with torch.inference_mode():
        want = model.generate(ids, max_new_tokens=24, do_sample=False, min_new_tokens=24)[0, 300:].tolist()
    eagle = None
    if kind == "tree_eagle3":
        ecfg = Eagle3Config.from_target_config(model.config, draft_vocab_size=128)
        torch.manual_seed(6)
        eagle = Eagle3Drafter(ecfg, embed_tokens=model.model.embed_tokens).to(DEV, model.lm_head.weight.dtype).eval()
        chosen = torch.sort(torch.randperm(512)[:128]).values
        eagle.d2t.copy_((chosen - torch.arange(128)).to(DEV))
    cls = {
        "stock": None,
        "fused": FusedDecoder,
        "tree": lambda m, c: TreeDecoder(m, c, tree=default_template(7), pld=4),
        "tree_eagle3": lambda m, c: TreeDecoder(
            m, c, tree=default_template(7), pld=4, eagle=eagle, eagle_tokens=8, eagle_depth=4, eagle_top_k=4
        ),
    }[kind]
    gd.set_decoder_class(cls)
    try:
        got, *_ = gd.graph_generate(model, ids, 24)
    finally:
        gd.set_decoder_class(None)
    assert got[:24] == want, (got[:24], want)
