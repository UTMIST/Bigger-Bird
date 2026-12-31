"""Render a standalone Stage T comparison from the audited records, without a server."""

from pathlib import Path
from statistics import median

import numpy as np

from experiments.atlas.atlas_t_report import ROOT, check_round, load_run, summary

OUT = Path(__file__).resolve().parents[2] / "docs/figures" / "atlas-t.html"


def matrix(mode):
    """Article blocks only. The instruction and global question aren't blocks here."""
    cells = []
    for row in range(8):
        for col in range(row + 1):
            allowed = row == col or mode == "full6" or (mode == "anchor6" and col == 0)
            cells.append(f'<rect x="{10 * col}" y="{10 * row}" width="8" height="8" rx="1.5" '
                         f'opacity="{1 if allowed else 0.13}"/>')
    return '<svg aria-hidden="true" viewBox="0 0 78 78" fill="currentColor">' + "".join(cells) + "</svg>"


def render():
    dev, fresh, live, anchor = [load_run(ROOT / (name + ".json.gz"))
                                for name in ("tdev1", "tfresh1", "tlive2", "tanchor1")]
    check_round(dev, fresh, anchor, anchor_live=live)
    timing = []
    series = {name: [r["arms"][key]["pipeline_ms"] for r in live["rows"]]
              for key, name in [("original", "Original"), ("anchor6", "New index")]}
    scale = max(np.percentile(ms, 90) for ms in series.values())
    for label, ms in series.items():
        mid, p90 = median(ms), np.percentile(ms, 90)
        timing.append(f'''<tr><th scope="row">{label}</th>
<td><div class="track"><i style="width:{100*p90/scale:.3f}%"></i><b style="width:{100*mid/scale:.3f}%"></b></div></td>
<td>{mid:.0f} ms</td><td>{p90:.0f} ms</td></tr>''')
    modes = ["sparse6", "anchor6", "full6"]
    stats = [summary(anchor["rows"], m) for m in modes]
    text = summary(anchor["rows"], "text6")
    cells = []
    for label, metric in [("Probe edges", "edge_fraction"), ("Both titles", "both"), ("Exact answers", "em")]:
        numbers = [f'{s[metric]:.1%}' if metric == "edge_fraction" else str(s[metric]) for s in stats]
        cells.append(f'<tr><th scope="row">{label}</th>' + "".join(f"<td>{v}</td>" for v in numbers) + "</tr>")
    return PAGE.format(bars="".join(timing), numbers="".join(cells),
                       diagrams="".join(f"<td>{matrix(k)}</td>" for k in modes),
                       words_both=text["both"], words_em=text["em"])


PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Bigger Bird · Search latency and article attention</title>
<style>
:root {{ color-scheme:light dark; --ink:var(--foreground,light-dark(#182936,#e6eef3));
 --sub:var(--muted-foreground,light-dark(#516371,#a9b9c4)); --line:var(--border,light-dark(#dce4e8,#344652));
 --teal:var(--chart-2,light-dark(#05786c,#55d4c1)); --blue:var(--chart-1,light-dark(#3963ad,#96baff)); }}
body {{ margin:0 auto; max-width:760px; font:16px/1.45 var(--font-sans,system-ui,sans-serif); color:var(--ink) }}
h2 {{ margin:0 0 3px; font-size:20px; letter-spacing:-.025em; line-height:1.3 }}
p {{ color:var(--sub); margin:0; font-size:14px }}
section+section {{ margin-top:22px; padding-top:19px; border-top:1px solid var(--line) }}
table {{ width:100%; border-collapse:collapse; margin:13px 0 10px; font-variant-numeric:tabular-nums }}
td, th {{ padding:6px 0; white-space:nowrap; text-align:right; font-weight:600 }}
th {{ font-weight:500; font-size:14px }} th:first-child {{ text-align:left }}
thead th {{ font-size:13px; color:var(--sub) }}
.timing td:nth-child(n+3) {{ width:15% }} .timing th:first-child {{ width:21% }}
.timing td:nth-child(2) {{ padding:0 8px }}
.track {{ height:14px; position:relative; color:var(--blue) }}
.track>* {{ position:absolute; inset:0 auto 0 0; background:currentColor; border-radius:0 3px 3px 0 }}
.track i {{ opacity:.28 }} .timing tbody tr+tr .track {{ color:var(--teal) }}
.masks {{ table-layout:fixed }} .masks :is(th,td):not(:first-child) {{ width:22%; text-align:center }}
.masks svg {{ width:min(76px,82%); display:block; margin:0 auto 5px; color:var(--blue) }}
.masks td:nth-child(3) svg {{ color:var(--teal) }}
.masks tbody tr+tr {{ border-top:1px solid var(--line) }}
@media(max-width:480px) {{
 h2 {{ font-size:18px }} td,th {{ font-size:13px }} thead th {{ font-size:12px }}
 .timing td:nth-child(n+3) {{ width:19% }} .timing th:first-child {{ width:27% }}
 .masks :is(th,td):not(:first-child) {{ width:22.5% }}
}}
</style></head><body>
<section>
<h2>From question to decoded answer</h2>
<p>64 warm queries · 371M externally indexed tokens · Nemotron 8B on one B200</p>
<table class="timing" aria-label="Total elapsed time, including search">
<thead><tr><th>Search</th><th></th><th>Median</th><th>90th pct.</th></tr></thead>
<tbody>{bars}</tbody></table>
<p>Both runs used the same reader. The new index stores frequent word weights and ranks only matching
articles. The top 32 results stayed identical on all 512 checks. Times exclude setup and network.</p>
</section>
<section>
<h2>Which articles can read one another?</h2>
<p>512 HotpotQA questions · Eight search hits per probe · Up to six articles in the answer prompt</p>
<table class="masks" aria-label="Article connectivity and measured quality">
<thead><tr><th>Attention</th><th>Isolated</th><th>Share first</th><th>Full</th></tr></thead>
<tbody><tr><th>Allowed reads</th>{diagrams}</tr>{numbers}</tbody></table>
<p>Solid squares show allowed connections. Each row is an article; the question can always read all eight.
Edge percentages count token pairs, not time. Without a probe, the same rule found both titles
{words_both} times and got {words_em} exact answers.</p>
</section>
</body></html>
"""


if __name__ == "__main__":
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(render(), encoding="utf-8")
