"""Record the demo video.

Drives the real UI against a running stack, then converts the capture to a GIF
for the README and an MP4 for a release asset. Nothing here is staged: the
answers, the graph and the approval card are whatever the system actually
produces.

Pacing matters more than length. Each beat holds for three to six seconds so a
viewer can read what changed, rather than watching a cursor blur through the
interface.

    # with the stack running on :8070
    python scripts/record_demo.py

Requires playwright and ffmpeg.
"""

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
VIDEO_DIR = ROOT / "docs" / ".capture"
DOCS = ROOT / "docs"

VIEWPORT = {"width": 1280, "height": 900}

# A research run takes fifteen to twenty seconds of real model work, during which
# the screen shows three bouncing dots. Left in, that is most of a short teaser
# spent watching a spinner. Each wait is recorded and later cut down to this,
# which is long enough to register that the system is working and no longer.
WAIT_KEEP_SECONDS = 1.6

DEMO_QUESTION = (
    "What are the main follow-ups to FlashAttention that target long-context inference, "
    "and where do they disagree?"
)
# Deliberately outside the corpus, so coverage comes out low and the approval
# gate opens. Showing the system decline to answer thinly is the point.
THIN_QUESTION = "Which diffusion models are used for protein structure prediction from cryo-EM?"


def beat(page, seconds: float) -> None:
    """Hold a frame long enough to be read."""
    page.wait_for_timeout(int(seconds * 1000))


def capture(page, name: str) -> None:
    page.screenshot(path=str(DOCS / name))


def record(base_url: str) -> tuple[Path, list[tuple[float, float]]]:
    """Drive the UI, returning the capture and the intervals worth cutting.

    Timing is measured from the moment the recording context is created, which
    is the zero point of the video Playwright writes.
    """
    if VIDEO_DIR.exists():
        shutil.rmtree(VIDEO_DIR)
    VIDEO_DIR.mkdir(parents=True, exist_ok=True)

    waits: list[tuple[float, float]] = []

    with sync_playwright() as p:
        browser = p.chromium.launch()
        context = browser.new_context(
            viewport=VIEWPORT,
            record_video_dir=str(VIDEO_DIR),
            record_video_size=VIEWPORT,
        )
        started = time.monotonic()
        page = context.new_page()

        def elapsed() -> float:
            return time.monotonic() - started

        def wait_for(selector: str, timeout: int = 240_000) -> None:
            """Wait for the model, recording how long it kept the screen idle."""
            begin = elapsed()
            page.wait_for_selector(selector, timeout=timeout)
            waits.append((begin, elapsed()))

        # 1. The corpus, and the kinds of question this answers.
        page.goto(base_url, wait_until="networkidle")
        beat(page, 3.5)
        capture(page, "01-empty-state.png")

        # 2. Ask, and watch the evidence subgraph get drawn.
        page.locator(".chip").first.click()
        wait_for(".msg.bot .bubble")
        beat(page, 4.5)
        capture(page, "02-answer-with-graph.png")

        # 3. A citation is a node: click one and the paper is ringed.
        page.locator(".citation-chip").nth(1).click()
        beat(page, 4.0)
        capture(page, "03-citation-highlight.png")

        page.locator(".citation-chip").nth(3).click()
        beat(page, 2.5)

        # 4. The trace: which agent ran and what it decided.
        page.locator(".tab[data-tab=trace]").click()
        beat(page, 4.5)
        capture(page, "04-trace.png")
        page.locator(".tab[data-tab=graph]").click()
        beat(page, 2.0)

        # 5. A question the corpus cannot answer well. The run stops and asks.
        page.locator("#clear").click()
        beat(page, 1.5)
        page.fill("#prompt", THIN_QUESTION)
        beat(page, 1.5)
        page.click("#send")
        wait_for("#hitl-card")
        beat(page, 5.0)
        capture(page, "05-human-approval.png")

        # 6. A person edits the proposal rather than rubber-stamping it.
        for index in (0, 1):
            page.locator(".proposal-item input[type=checkbox]").nth(index).uncheck()
            beat(page, 1.2)
        capture(page, "06-approval-edited.png")
        beat(page, 1.5)

        # 7. Decline, and the answer says plainly that coverage was thin.
        page.click("#reject-ingest")
        wait_for(".msg.bot .bubble")
        beat(page, 5.0)
        capture(page, "07-answer-after-reject.png")

        context.close()
        browser.close()

    videos = list(VIDEO_DIR.glob("*.webm"))
    if not videos:
        raise SystemExit("Playwright produced no video.")
    return videos[0], waits


# The GIF is a teaser, not the whole demo: a full run at a readable frame rate
# lands around 20 MB, which GitHub will not play inline. The MP4 carries the
# complete walkthrough as a release asset.
GIF_FPS = 5
GIF_WIDTH = 580
# Cap after the waiting is removed, so the budget buys content rather than
# spinner. The whole run trims to about 45 s; this keeps the opening beats
# through the first answer and its citations.
GIF_MAX_SECONDS = 24


def keep_ranges(waits: list[tuple[float, float]], total: float) -> list[tuple[float, float]]:
    """Turn recorded waits into the ranges worth keeping.

    Each wait is truncated to WAIT_KEEP_SECONDS rather than removed outright.
    Cutting it entirely would make the answer appear the instant the question was
    asked, which misrepresents what the system does; keeping all of it means most
    of the teaser is a spinner.
    """
    ranges: list[tuple[float, float]] = []
    cursor = 0.0

    for begin, end in sorted(waits):
        if begin > cursor:
            ranges.append((cursor, begin))
        ranges.append((begin, min(begin + WAIT_KEEP_SECONDS, end)))
        cursor = max(cursor, end)

    if cursor < total:
        ranges.append((cursor, total))

    return [(a, b) for a, b in ranges if b - a > 0.15]


def probe_duration(path: Path) -> float:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
        check=True, capture_output=True, text=True,
    )
    return float(out.stdout.strip())


def cap_total(ranges: list[tuple[float, float]], budget: float) -> list[tuple[float, float]]:
    """Keep ranges until the trimmed running time reaches the budget."""
    out: list[tuple[float, float]] = []
    used = 0.0
    for begin, end in ranges:
        span = end - begin
        if used + span <= budget:
            out.append((begin, end))
            used += span
        else:
            remaining = budget - used
            if remaining > 0.4:
                out.append((begin, begin + remaining))
            break
    return out


def build_trim_filter(ranges: list[tuple[float, float]], scale: str) -> str:
    """A trim/concat chain that drops the dead stretches."""
    parts = []
    for i, (begin, end) in enumerate(ranges):
        parts.append(f"[0:v]trim={begin:.3f}:{end:.3f},setpts=PTS-STARTPTS[s{i}]")
    joined = "".join(f"[s{i}]" for i in range(len(ranges)))
    parts.append(f"{joined}concat=n={len(ranges)}:v=1:a=0[trimmed]")
    parts.append(f"[trimmed]{scale}[out]")
    return ";".join(parts)


def convert(source: Path, waits: list[tuple[float, float]]) -> None:
    """webm to a README-sized GIF and a release-sized MP4.

    The MP4 keeps the run exactly as it happened. The GIF drops the waiting, so a
    reader sees what the system does rather than how long it thinks.
    """
    mp4 = DOCS / "demo.mp4"
    gif = DOCS / "demo.gif"
    palette = VIDEO_DIR / "palette.png"

    subprocess.run(
        ["ffmpeg", "-y", "-i", str(source), "-movflags", "+faststart",
         "-vf", "scale=1280:-2", "-c:v", "libx264", "-crf", "26", "-preset", "slow", str(mp4)],
        check=True, capture_output=True,
    )

    total = probe_duration(source)
    ranges = keep_ranges(waits, total)
    removed = total - sum(b - a for a, b in ranges)
    ranges = cap_total(ranges, GIF_MAX_SECONDS)
    print(f"  waiting cut from the GIF: {removed:.1f}s of {total:.1f}s")

    scale = f"fps={GIF_FPS},scale={GIF_WIDTH}:-1:flags=lanczos"
    trim = build_trim_filter(ranges, scale)

    # Two passes: a generated palette keeps the dark UI from banding.
    subprocess.run(
        ["ffmpeg", "-y", "-i", str(source),
         "-filter_complex", f"{trim};[out]palettegen=stats_mode=diff[p]",
         "-map", "[p]", str(palette)],
        check=True, capture_output=True,
    )
    subprocess.run(
        ["ffmpeg", "-y", "-i", str(source), "-i", str(palette),
         "-filter_complex", f"{trim};[out][1:v]paletteuse=dither=bayer:bayer_scale=3[g]",
         "-map", "[g]", "-loop", "0", str(gif)],
        check=True, capture_output=True,
    )

    print(f"  demo.gif: {gif.stat().st_size / 1024 / 1024:.2f} MB "
          f"({probe_duration(gif):.1f}s)")
    print(f"  demo.mp4: {mp4.stat().st_size / 1024 / 1024:.2f} MB ({total:.1f}s)")

    if gif.stat().st_size > 5 * 1024 * 1024:
        print("  WARNING: the GIF is over 5 MB; drop GIF_FPS or GIF_WIDTH.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://localhost:8070")
    parser.add_argument("--skip-convert", action="store_true")
    parser.add_argument("--keep-capture", action="store_true",
                        help="keep the raw webm so GIF settings can be retuned")
    parser.add_argument("--reconvert", action="store_true",
                        help="rebuild from the kept capture without recording again")
    args = parser.parse_args()

    if not shutil.which("ffmpeg"):
        sys.exit("ffmpeg is not on PATH.")

    if args.reconvert:
        captures = list(VIDEO_DIR.glob("*.webm"))
        if not captures:
            sys.exit("No kept capture in docs/.capture; record with --keep-capture first.")
        waits = json.loads((VIDEO_DIR / "waits.json").read_text(encoding="utf-8"))
        convert(captures[0], [tuple(w) for w in waits])
        return

    print("Recording against", args.url)
    source, waits = record(args.url)
    print(f"Captured {source.name}; {len(waits)} model waits recorded")

    (VIDEO_DIR / "waits.json").write_text(json.dumps(waits), encoding="utf-8")

    if not args.skip_convert:
        convert(source, waits)
        if not args.keep_capture:
            shutil.rmtree(VIDEO_DIR, ignore_errors=True)


if __name__ == "__main__":
    main()
