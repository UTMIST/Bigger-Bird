"""Rebuild the offline benchmark explorer from local runs and documented historical tables."""

from pathlib import Path
from collections import defaultdict
from statistics import mean
import json
from experiments.atlas.atlas_report import read
from experiments.search.score_archive import load
from experiments.dual_memory.stage_u_report import add_full_control, load_validation, task_means

HERE = Path(__file__).resolve().parent
R = HERE / "atlas" / "results"
out = HERE.parent / "docs/figures" / "bigger-bird-benchmarks.html"
# One name per method, the same as in docs/RESEARCH_STATUS.md.
names = dict(
    prf16k_u2k="Search + Re-read (main method)",
    att16k_u2k="Search + Re-read, attention picks search 2",
    ke16k_u2k="Search + Re-read, no second search",
    ke2k="Hybrid search only",
    ec2k="Embedding search + check",
    dense="Full attention",
    e128="Embedding cut + Bigger Bird v3",
    e_r2k="Embedding cut + Bigger Bird v3 + Re-read, last token",
    e_q2k="Embedding cut + Bigger Bird v3 + Re-read, question",
    e_u2k="Embedding cut + Bigger Bird v3 + Re-read",
    gem1k="GemFilter · 1K",
    gem2k="GemFilter · 2K",
    gem2k_f="GemFilter · 2K + question",
)


def score(rows):
    data = {}
    for k, name in names.items():
        if not all(k in r["arms"] for r in rows.values()):
            continue
        by = defaultdict(list)
        for r in rows.values():
            by[r["task"]].append(r["arms"][k]["score"])
        data[name] = round(100 * mean(mean(v) for v in by.values()), 5)
    return data


def counts(n, pairs):
    return {k: 100 * v / n for k, v in pairs.items()}


def panels():
    scores = load()

    def runs(tag):
        return {r["name"]: r for r in scores[tag]}


    b, m, four_m, ru = [runs(k) for k in ["f_bl128", "f_bl1m", "f_bl4m", "f_ruler4m"]]
    assert list(map(len, [b, m, four_m, ru])) == [80, 80, 40, 37]
    # R.4 and H.2, same 90 questions, rubric grading.
    chat = counts(
        90, {names[k]: sum(r["arms"][k]["score"] for r in scores["f_lme"]) for k in list(names)[:6]}
    )
    common = list(map(score, [b, m, four_m, ru])) + [chat]
    matrix = {n: [x.get(n) for x in common] for n in list(names.values())[:6]}
    reports = []

    def add(title, subtitle, rows, note, source, unit="%"):
        reports.append(
            dict(
                title=title,
                subtitle=subtitle,
                rows=rows,
                note=note,
                source=source,
                unit=unit,
            )
        )

    records = read(R / "atlas_20261230" / "s2fresh")
    arms = dict(
        guided2="Attention · 2 articles",
        text2="Word matching · 2",
        lexical="Word matching · 8",
        bm2="BM25 · 2",
        bm8="BM25 · 8",
        bm32="BM25 · 32",
        closed="Question only",
    )
    for key, title in [
        ("em", "Exact answer"),
        ("both", "Both articles found"),
        ("f1", "Answer F1"),
    ]:
        rows = {
            label: 100 * mean(r["arms"][k][key] for r in records)
            for k, label in arms.items()
        }
        if key == "both":
            neutral = (
                (R / "atlas_20261230/s2edit/neutral.jsonl").read_text().splitlines()
            )
            controls = [json.loads(line) for line in neutral]
            assert [x["id"] for x in controls] == [x["id"] for x in records]
            rows["Generic probe · 2"] = 100 * mean(
                set(r["support"]) <= set(x["titles"])
                for r, x in zip(records, controls, strict=True)
            )
        note = (
            "Attention beat the two-article word rule on evidence retrieval (p = 0.0043). The generic probe replaced the question only in the attention pass."
            if key == "both"
            else "Attention used 1,902 input tokens on average including its probe. The eight-article word rule used 805. The exact-answer gain over the two-article word rule was inconclusive (p = 0.20)."
        )
        add(
            "HotpotQA · " + title,
            "256 questions · 371M indexed tokens · external archive",
            rows,
            note,
            "S2 · s2fresh",
        )
    # I.1. Separate sample from R.4.
    def earlier_score(arm):
        by = defaultdict(list)
        for r in scores["i_ruler4m"]:
            by[r["task"]].append(r["arms"][arm]["score"])
        assert len(by) == 13
        return 100 * mean(mean(values) for values in by.values())

    add(
        "RULER · Earlier 4M run",
        "37 prompts · 13 equally weighted tasks",
        {
            "Both rankings + check": earlier_score("uc2k_s"),
            "Bigger Bird v3 + check": earlier_score("c2k_s"),
            "Embedding search + check": earlier_score("ec2k_s"),
            "Bigger Bird v3 ranking, no check": earlier_score("m2k_s"),
            "Embedding search, no check": earlier_score("e2k_s"),
            "Bigger Bird v3 + Re-read": earlier_score("z16k_2k"),
            "Bigger Bird v3 + check · 256": earlier_score("c2k"),
            "BM25 + check · 256": earlier_score("kc2k"),
            "Embedding search + check · 256": earlier_score("ec2k"),
            "Bigger Bird v3 alone": earlier_score("fixed"),
        },
        "Passage size was 64 tokens unless marked 256. This sample uses different question indices from the overview. Bigger Bird v3 + check took 130 s and embedding search + check 5.9 s per prompt.",
        "I.1 · ruler_20261211",
    )
    add(
        "BABILong · Number of re-reads",
        "128K · 160 fresh prompts · exact answers",
        counts(
            160,
            {
                "Full attention": 58,
                "Bigger Bird v3 alone": 41,
                "Bigger Bird v3 + Re-read · 16K": 64,
                "Bigger Bird v3 + Re-read · 16K → 2K": 77,
                "Bigger Bird v3 + Re-read · 16K → 2K → 512": 86,
            },
        ),
        "The 16K → 2K version was the planned comparison. The 512 version was exploratory. The oracle given the reference facts scored 93/160.",
        "G.2 + G.4",
    )

    def graded(arm):
        return sum(r["arms"][arm]["score"] for r in scores["f_lme"])

    add(
        "LongMemEval · Chat history",
        "90 questions · graded answers",
        dict(
            chat,
            **counts(
                90,
                {
                    "Bigger Bird v3 alone": graded("fixed"),
                    "Bigger Bird v3 + check": graded("c2k"),
                    "Embedding search, no check": graded("e2k"),
                    "BM25": graded("r2k"),
                    "BM25 + check": graded("kc2k"),
                    "Both rankings + check": graded("uc2k"),
                    "Bigger Bird v3 + Re-read": graded("z16k_2k"),
                    "Bigger Bird v3 + Re-read · 4 passes": graded("z16k_2k_512"),
                    "Bigger Bird v3 + Re-read · 5 passes": graded("z16k_2k_512_128"),
                },
            ),
        ),
        "About 115K tokens per history. Some answers were graded with the method visible. More rereads did not consistently improve scores.",
        "H.2 + H.3 + R.4",
    )
    for tag, base, size in [("gem_bl1m", m, "1M"), ("gem_bl128", b, "128K")]:
        other = runs(tag)
        ids = other.keys() & base.keys()
        assert len(ids) == 40 and all(
            base[i]["question_hash"] == other[i]["question_hash"] for i in ids
        )
        rows = score({i: base[i] for i in ids}) | score({i: other[i] for i in ids})
        add(
            "GemFilter · " + size,
            "BABILong · 40 shared fresh prompts · exact answers",
            rows,
            "Local GemFilter reproduction on the same checkpoint and questions. Only the overlapping fresh subset is included. Scores differ from the 80-question overview.",
            "R.4 · " + tag,
        )
    e = runs("f_ezoom1m")
    assert e.keys() == m.keys()
    add(
        "BABILong · Selection at 1M",
        "80 questions · exact answers",
        score(e) | score(m),
        "The embedding cut retains 128K tokens. Selection narrows the read to 2K using the last token, question tokens or both.",
        "R.4 · f_ezoom1m + f_bl1m",
    )
    add(
        "Multikey · 4M",
        "16 prompts · four keys, one target · exact retrieval",
        counts(
            16,
            {
                "Full attention": 3,
                "Bigger Bird v3 alone": 9,
                "Bigger Bird v3 + Re-read · 16K": 16,
                "Bigger Bird v3 + Re-read · 16K → 2K": 16,
                "Bigger Bird v3 + Re-read · 16K → 2K → 512": 15,
                "Bigger Bird v3 + Re-read · 16K → 2K, original positions": 11,
            },
        ),
        "Full attention used stored teacher-forced results. BM25 also got 12/12 on a smaller subset. This is one task only.",
        "G.3",
    )
    for label, values, unit, caption in [
        (
            "Accuracy",
            [22 / 24 * 100, 22 / 24 * 100, 100],
            "%",
            "24 held-out prompts · single needle · depth 0.5",
        ),
        (
            "Prefill",
            [16.25, 6.10, 8.61],
            "s",
            "30 prompts · mean seconds · lower is faster",
        ),
    ]:
        add(
            "Bigger Bird v3 · " + label,
            caption,
            dict(
                zip(
                    ["Full attention", "Bigger Bird v3 · 4K window", "Bigger Bird v3 · 16K window"],
                    values,
                )
            ),
            "DeepSeek R1 Distill Llama 8B at about 128K tokens. Six tuning prompts are excluded from accuracy and included in prefill timing.",
            "RESULTS.md · Confirmation",
            unit,
        )
    legacy = {}
    short = {}
    for line in (HERE.parent / "AGENTS.md").read_text().splitlines():
        cells = [c.strip().replace("**", "") for c in line.strip("|").split("|")]
        if (
            len(cells) == 8
            and "(exp " in cells[0]
            and cells[5].endswith("%")
            and "k=2048" not in cells[0]
        ):
            short[
                cells[0].replace(
                    "CoarseToFine blocks=256, fine_k=512", "CoarseToFine · 512"
                )
            ] = float(cells[5][:-1])
        if len(cells) == 8 and cells[6].endswith("%") and "(exp " in cells[0]:
            legacy[
                cells[0]
                .replace("DynamicContext v2, tokens_per_key=16", "DynamicContext · 16")
                .replace("CoarseToFine blocks=256, fine_k=512", "CoarseToFine · 512")
            ] = float(cells[6][:-1])
    assert len(legacy) >= 10
    add(
        "Early sparse methods · 64K",
        "64K characters · single needle · R1 Distill Llama 8B",
        short,
        "Historical sweep, typically 30 prompts per method. Zero means the experiment retrieved no correct answers. Missing runs are omitted.",
        "AGENTS.md · historical RULER table",
    )
    add(
        "Early sparse methods · 128K",
        "128K characters (about 36K tokens) · single needle",
        legacy,
        "Historical sweep on R1. Most cells used 30 prompts, larger budgets sometimes only 5–15. Hardware and tuning varied. Missing runs are omitted.",
        "AGENTS.md · historical RULER table",
    )
    # Keep this separate from the older 37-prompt column and the poster's historical panels.
    validation = add_full_control(load_validation())
    readers = dict(
        r="Search + Re-read",
        full="Full probe control",
        shared="Shared blocks",
        loop="Shared + loop",
        r_mem="Search + Re-read + word counter",
        full_mem="Full probe + word counter (post hoc)",
        shared_mem="Shared + word counter",
        combined="Shared + loop + word counter",
    )
    add(
        "RULER · 4M, and a word counter side test",
        "104 paired prompts · 13 equally weighted tasks · score out of 100",
        {label: 100 * mean(task_means(validation, k).values()) for k, label in readers.items()},
        "The word counter is a side test, not our method. All of its gain came from 16 word-frequency prompts. The model chose when to use a counter. The full probe control uses all causal pairs within the same retrieved selection as shared blocks.",
        "Stage U · validation A + B",
        "",
    )
    add(
        "RULER · 4M time per prompt",
        "Same 104 prompts · mean seconds on B200 · lower is faster",
        {label: mean(r["arms"][k]["seconds"] for r in validation) for k, label in readers.items()},
        "Includes cold indexing on retrieval prompts. The count route scans the text directly. Shared work is timed once and charged to each path. Setup and file transfers are excluded.",
        "Stage U · validation A + B",
        "s",
    )
    return {"matrix": matrix, "reports": reports}


if __name__ == "__main__":
    marker = '<script type="application/json" id="data">'
    head, tail = out.read_text().split(marker)
    out.write_text(
        head
        + marker
        + json.dumps(panels(), ensure_ascii=False).replace("<", r"\u003c")
        + "</script>"
        + tail.split("</script>", 1)[1]
    )
