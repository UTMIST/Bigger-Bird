"""Exp 31 step 4: tree verify (chain + confidence-branched leaf siblings) with the wg PATHS read; spec == plain."""
import pytest
import torch

H100 = torch.cuda.is_available() and torch.cuda.get_device_capability() == (9, 0)
h100 = pytest.mark.skipif(not H100, reason="Hopper sm_90 required")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_kv_move_all_layers():
    from experiments.exp_31_fast_spec.verify_kernel import kv_move
    L, hk, cap = 3, 4, 50
    kc = [torch.randint(0, 256, (hk, cap, 64), dtype=torch.uint8, device="cuda") for _ in range(L)]
    vc = [torch.randint(0, 256, (hk, cap, 64), dtype=torch.uint8, device="cuda") for _ in range(L)]
    kn = [torch.randn(hk, cap, device="cuda").half() for _ in range(L)]
    vn = [torch.randn(hk, cap, device="cuda").half() for _ in range(L)]
    ref = [[x.clone() for x in xs] for xs in (kc, kn, vc, vn)]
    mk = lambda xs: torch.tensor([x.data_ptr() for x in xs], dtype=torch.int64, device="cuda")
    src = torch.tensor([37], device="cuda")
    dst = torch.tensor([21], device="cuda")
    kv_move((mk(kc), mk(kn), mk(vc), mk(vn)), kc[0], kn[0], src, dst, L)
    for xs, rs in zip((kc, kn, vc, vn), ref):
        for x, r in zip(xs, rs):
            r[:, 21] = r[:, 37]
            assert torch.equal(x, r)


@h100
@pytest.mark.parametrize("draft_int4", [None, "all"])
def test_fast_spec_tree_verify_lossless(draft_int4):
    """Tree rounds (chain gamma + leaf siblings) emit exactly the plain-step tokens; INT4 drafts lower agreement,
    which exercises sibling hits and the K / V slot move."""
    from transformers import LlamaConfig, LlamaForCausalLM
    from bigger_bird.runtime.fp8 import install_fp8
    from experiments.exp_31_fast_spec.fast_spec import FastSpecDecoder
    torch.manual_seed(0)
    cfg = LlamaConfig(vocab_size=256, hidden_size=1024, intermediate_size=1024, num_hidden_layers=2,
                      num_attention_heads=8, num_key_value_heads=2, max_position_embeddings=4096, rms_norm_eps=1e-5)
    m = LlamaForCausalLM(cfg).to(device="cuda", dtype=torch.bfloat16).eval()
    install_fp8(m)
    hits = 0
    for seed in range(3):
        g = torch.Generator(device="cpu").manual_seed(seed)
        ids = torch.randint(0, 256, (1, 1500 + 37 * seed), generator=g).cuda()
        dec, _ = FastSpecDecoder.from_prefill(m, ids, max_new=96, gammas=(7, 11), k_ws=2, sink=128, window=128,
                                              rb=64, backend="triton", read_kernel="wg", draft_int4=draft_int4)
        first = int(dec.token)
        p2, p1 = int(ids[0, -2]), int(ids[0, -1])
        ref, _ = dec.generate(64, gamma=0, graph=True)
        for gamma, nd, nsib in ((7, 2, 4), (11, 3, 4), (11, 3, 2)):
            dec.rewind_to(0, first, prev2=p2, prev1=p1, reset_lookup=True)
            toks, info = dec.generate(64, gamma=gamma, n_dfwd=nd, hier_k=4, graph=True, tree_sib=nsib)
            assert toks == ref, f"seed {seed} tree g{gamma} d{nd} s{nsib} mismatch (sib hits {info['sib_hits']})"
            hits += info["sib_hits"]
            dec.rewind_to(0, first, prev2=p2, prev1=p1, reset_lookup=True)
            toks_e, _ = dec.generate(64, gamma=gamma, n_dfwd=nd, hier_k=4, graph=False, tree_sib=nsib)
            assert toks_e == ref, "eager tree mismatch"
    print(f"draft_int4={draft_int4}: sibling hits {hits}")
    if draft_int4 == "all":
        assert hits > 0, "no sibling was ever accepted: the K / V move path went untested"
