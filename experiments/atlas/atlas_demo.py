"""Refresh the recorded example inside atlas_demo.html from local experiment results."""
import argparse
import json
from pathlib import Path

from experiments.atlas.atlas_report import read

HERE = Path(__file__).parent
EXAMPLE = "5ab84bf555429916710eb01f"
START = '<script id="trace" type="application/json">'


def example(path):
    cfg = json.loads((path / "s2p" / "run.json").read_text())
    rows = read(path / "s2p")
    edits = json.loads((path / "s2edit" / "edits.json").read_text())
    edit, = [x for x in edits["records"] if x["id"] == EXAMPLE]
    row = rows[edit["i"]]
    assert row["id"] == edit["id"] and row["answer"] == edit["original"]
    first = row["arms"]["bm32"]["ids"]
    guided, = row["trace"]["guided2"]
    text, = row["trace"]["text2"]
    assert edit["src"] == guided["src"] == text["src"] == first[0]
    assert edit["dst"] == guided["dst"] and guided["dst"] not in first
    assert guided["text2"] == text["text2"] and guided["attention"] > text["attention"]
    assert row["arms"]["guided2"]["response"] == edit["both"]["response"]
    assert not edit["source_only"]["hit"] and edit["both"]["hit"] and edit["changed"]["hit"]
    assert edit["both"]["n"] == edit["changed"]["n"]
    assert len(first) == 32 and row["arms"]["guided2"]["both"]
    pages = row["pages"]
    assert [pages[str(i)][0] for i in [edit["src"], edit["dst"]]] == ["Euromarché", "Carrefour"]
    return dict(indexTokens=cfg["index"]["tokens"], docCount=cfg["index"]["docs"], id=EXAMPLE,
                question=row["question"], probe=row["probe_tokens"], hits=[pages[str(i)] for i in first],
                choices=[dict(title=pages[str(e["dst"])][0], offset=pages[str(e["dst"])][1],
                              score=e["attention"], lexical=e["text2"]) for e in [guided, text]],
                experiment=edit)


def refresh(html, data):
    header, rest = html.split(START)
    _, footer = rest.split("</script>", 1)
    value = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("<", r"\u003c")
    return header + START + value + "</script>" + footer


def record(file, out, channel):
    """Save the time-seekable canvas as a silent clip. Requires Playwright, Chrome and ffmpeg."""
    import base64
    import subprocess
    from playwright.sync_api import sync_playwright

    fps = 30
    with sync_playwright() as p:
        browser = p.chromium.launch(channel=channel)
        page = browser.new_page(reduced_motion="reduce")
        page.goto(file.as_uri())
        page.wait_for_function("window.replayAt !== undefined")
        frames = round(fps * page.evaluate("duration"))
        args = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-n", "-f", "image2pipe",
                "-framerate", str(fps), "-vcodec", "png", "-i", "-", "-an", "-c:v", "libx264",
                "-pix_fmt", "yuv420p", "-crf", "16", "-movflags", "+faststart", str(out)]
        with subprocess.Popen(args, stdin=subprocess.PIPE) as enc:
            for i in range(frames):
                png = page.evaluate("t => { frame(t); return canvas.toDataURL().split(',')[1] }", i/fps)
                enc.stdin.write(base64.b64decode(png))
            enc.stdin.close()
            if enc.wait():
                raise RuntimeError("ffmpeg failed")
        browser.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--results", type=Path, default=HERE / "results" / "atlas_20261230")
    p.add_argument("--check", action="store_true")
    p.add_argument("--record", type=Path, help="Optional new path for the silent MP4")
    p.add_argument("--channel", default="chrome")
    a = p.parse_args()
    file = HERE / "atlas_demo.html"
    old = file.read_text()
    new = refresh(old, example(a.results))
    if a.check:
        assert new == old, "Run python -m experiments.atlas.atlas_demo to refresh the trace"
    elif old != new:
        file.write_text(new)
    if a.record:
        record(file.resolve(), a.record, a.channel)
