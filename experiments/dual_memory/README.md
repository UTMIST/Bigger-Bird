# The 4M-token test (stage U)

**Question:** does Search + Re-read (Stage R) still work on fresh 4M-token prompts, and do extra steps help?

**Answer:** it scores **83.7 out of 100** in about 9 seconds a prompt, with no task-specific tools. None of the extra steps we tried improved the way it finds passages.

104 new RULER prompts, eight for each of 13 tasks, about 4.2 million tokens each. Frozen Nemotron 8B.

| Reader | All 13 tasks | Without the two word-counting tasks | Mean seconds |
|---|---:|---:|---:|
| **Search + Re-read (Stage R)** | **83.73** | **92.90** | 9.4 |
| + sparse attention while picking passages | 83.41 | 91.76 | 9.4 |
| + extra search rounds as well | 83.09 | 91.76 | 9.8 |
| Stage R + a word counter | 93.03 | 92.90 | 7.8 |

## Side test: a word counter

RULER has two tasks that ask for the most common words. Search does badly there: 0 and 67 out of 100. We gave the model a word counter for them, and the total rose to 93.03.

**Do not quote 93 as our method's score.** All of the gain comes from those two tasks. We added the counter after seeing RULER's task list, and a two-phrase text match makes the same choice of tool on all 104 prompts. It shows what a tool can do. It does not show that the model reads better.

## Read more

- [STAGE_U.md](STAGE_U.md): protocol, all results, cost
- [`docs/figures/stage-u.html`](../../docs/figures/stage-u.html): chart of scores and times (download it and open it in a browser)

## Check the stored results, no GPU

```bash
python -m experiments.dual_memory.stage_u_report
python -m pytest -q tests/test_dual_memory.py
```

The GPU commands are at the end of [STAGE_U.md](STAGE_U.md). The scores were made with the code at commit `267b832`.
