# Many documents (stages S and T)

**Question:** when an answer needs two articles, can the model's own attention find the second one?

**Answer:** it finds the right pair of articles more often. We have not shown that the final answers get better.

The model is a frozen Nemotron 8B. The 371 million tokens are a search index over 5.2 million Wikipedia article openings. The model never reads more than a few thousand of them at once.

## Results

| Test (new HotpotQA questions) | Attention picks the article | Word-matching rule | Is the difference real? |
|---|---:|---:|---|
| Stage S: both articles found, of 256 | **118** | 99 | Yes, p = 0.004 |
| Stage S: exact answers, of 256 | 114 | 106 | Not shown, p = 0.20 |

A simpler rule that keeps eight articles got 116 exact answers without using attention at all.

Stage T let every candidate article read the first hit:

| Of 512 new questions | Shared first article | Isolated articles (compared with shared) | Full attention |
|---|---:|---:|---:|
| Both articles found | 331 (p = 0.007) | 318 | **337** |
| Exact answers | 228 (p = 0.50) | 224 | **238** |

Question to answer now takes 164 ms instead of 254 ms (median of 64 questions). That gain comes from a faster word search on the CPU, not from the sparse attention.

## Read more

- [ATLAS.md](ATLAS.md): Stage S, protocol and results
- [ATLAS_T.md](ATLAS_T.md): Stage T, protocol and results
- [atlas_demo.html](atlas_demo.html): a recorded example. Download it and open it in a browser. It is one chosen case, not a benchmark.

## Check the stored results, no GPU

```bash
D=experiments/atlas/results/atlas_20261230
python -m experiments.atlas.atlas_report "$D" --round
python -m experiments.atlas.atlas_t_report "$D/tdev1.json.gz" "$D/tfresh1.json.gz" "$D/tanchor1.json.gz" \
  --live "$D/tlive1.json.gz" --anchor-live "$D/tlive2.json.gz"
python -m pytest -q tests/test_atlas.py tests/test_atlas_t.py
```

The GPU commands are at the end of [ATLAS.md](ATLAS.md) and [ATLAS_T.md](ATLAS_T.md).
