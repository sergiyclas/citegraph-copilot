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
import shutil
import subprocess
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
VIDEO_DIR = ROOT / "docs" / ".capture"
DOCS = ROOT / "docs"

VIEWPORT = {"width": 1280, "height": 900}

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


def record(base_url: str) -> Path:
    if VIDEO_DIR.exists():
        shutil.rmtree(VIDEO_DIR)
    VIDEO_DIR.mkdir(parents=True, exist_ok=True)

    with sync_playwright() as p:
        browser = p.chromium.launch()
        context = browser.new_context(
            viewport=VIEWPORT,
            record_video_dir=str(VIDEO_DIR),
            record_video_size=VIEWPORT,
        )
        page = context.new_page()

        # 1. The corpus, and the kinds of question this answers.
        page.goto(base_url, wait_until="networkidle")
        beat(page, 3.5)
        capture(page, "01-empty-state.png")

        # 2. Ask, and watch the evidence subgraph get drawn.
        page.locator(".chip").first.click()
        page.wait_for_selector(".msg.bot .bubble", timeout=240_000)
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
        page.wait_for_selector("#hitl-card", timeout=240_000)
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
        page.wait_for_selector(".msg.bot .bubble", timeout=240_000)
        beat(page, 5.0)
        capture(page, "07-answer-after-reject.png")

        context.close()
        browser.close()

    videos = list(VIDEO_DIR.glob("*.webm"))
    if not videos:
        raise SystemExit("Playwright produced no video.")
    return videos[0]


# The GIF is a teaser, not the whole demo: a full run at a readable frame rate
# lands around 20 MB, which GitHub will not play inline. The MP4 carries the
# complete walkthrough as a release asset.
GIF_START = 2
GIF_SECONDS = 30
GIF_FPS = 6
GIF_WIDTH = 680


def convert(source: Path) -> None:
    """webm to a README-sized GIF and a release-sized MP4."""
    mp4 = DOCS / "demo.mp4"
    gif = DOCS / "demo.gif"
    palette = VIDEO_DIR / "palette.png"

    subprocess.run(
        ["ffmpeg", "-y", "-i", str(source), "-movflags", "+faststart",
         "-vf", "scale=1280:-2", "-c:v", "libx264", "-crf", "26", "-preset", "slow", str(mp4)],
        check=True, capture_output=True,
    )

    segment = ["-ss", str(GIF_START), "-t", str(GIF_SECONDS)]
    scale = f"fps={GIF_FPS},scale={GIF_WIDTH}:-1:flags=lanczos"

    # Two passes: a generated palette keeps the dark UI from banding.
    subprocess.run(
        ["ffmpeg", "-y", *segment, "-i", str(source),
         "-vf", f"{scale},palettegen=stats_mode=diff", str(palette)],
        check=True, capture_output=True,
    )
    subprocess.run(
        ["ffmpeg", "-y", *segment, "-i", str(source), "-i", str(palette),
         "-lavfi", f"{scale}[x];[x][1:v]paletteuse=dither=bayer:bayer_scale=3",
         str(gif)],
        check=True, capture_output=True,
    )

    for path in (gif, mp4):
        print(f"  {path.name}: {path.stat().st_size / 1024 / 1024:.2f} MB")

    if gif.stat().st_size > 5 * 1024 * 1024:
        print("  WARNING: the GIF is over 5 MB; drop GIF_FPS, GIF_WIDTH or GIF_SECONDS.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://localhost:8070")
    parser.add_argument("--skip-convert", action="store_true")
    args = parser.parse_args()

    if not shutil.which("ffmpeg"):
        sys.exit("ffmpeg is not on PATH.")

    print("Recording against", args.url)
    source = record(args.url)
    print("Captured", source.name)

    if not args.skip_convert:
        convert(source)
        shutil.rmtree(VIDEO_DIR, ignore_errors=True)


if __name__ == "__main__":
    main()
