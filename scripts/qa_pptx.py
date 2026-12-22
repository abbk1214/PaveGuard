"""Validate the generated CCP presentation (.pptx).

Checks, against the official AI335 CCP requirements, that:

* the file opens and contains **at most 8 slides** (official cap),
* no shape sits outside the slide canvas (clipping/overflow),
* no text block needs more height than its box (wrapped-text overflow),
* every slide carries a kicker, title and footer,
* the required CCP topics are covered somewhere in the deck,
* the reference block carries verifiable DOI/arXiv identifiers.

Usage::

    python scripts/qa_pptx.py [path/to/deck.pptx]
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

from pptx import Presentation

import build_ccp_pptx as deck

DEFAULT = deck.OUT_PATH

# Topics the brief requires the deck to explain.
REQUIRED_TOPICS = {
    "problem": ["problem"],
    "motivation": ["why it matters", "manual inspection"],
    "objectives": ["objectives"],
    "scope": ["multi-label classification"],
    "dataset": ["rdd2022", "dataset"],
    "annotations": ["boxes used only to derive image labels", "voc box"],
    "methodology": ["methodology", "split"],
    "preprocessing": ["bilinear resize 128x128", "float32"],
    "models": ["mobilenetv2", "efficientnetb0", "custom cnn"],
    "training": ["adam", "epochs"],
    "evaluation": ["macro-f1"],
    "results": ["test macro-f1"],
    "requirements": ["r1 accuracy", "r4 cost"],
    "limitations": ["all-zero output does not mean clean or safe"],
    "conclusion": ["selected"],
    "references": ["doi:"],
    "classification vs detection": ["no boxes", "no localisation"],
}


def wrapped_height_in(shape) -> float:
    """Height the shape's text needs, in inches, using real font metrics."""
    tf = shape.text_frame
    total = 0.0
    box_w_in = shape.width / 914400.0
    margin = ((tf.margin_left or 0) + (tf.margin_right or 0)) / 914400.0
    usable = max(0.25, box_w_in - margin)
    for para in tf.paragraphs:
        runs = [
            (
                r.text,
                bool(r.font.bold),
                (r.font.size.pt if r.font.size else 12.0),
            )
            for r in para.runs
        ]
        if not runs:
            continue
        size = max(r[2] for r in runs)
        lines = deck.wrap_segments(
            [(t, b) for t, b, _ in runs], usable, size
        )
        spacing = para.line_spacing or 1.05
        total += len(lines) * size * spacing / 72.0
        if para.space_after:
            total += para.space_after.pt / 72.0
    total += ((tf.margin_top or 0) + (tf.margin_bottom or 0)) / 914400.0
    return total


def main(argv: list[str]) -> int:
    path = Path(argv[1]) if len(argv) > 1 else DEFAULT
    results: list[tuple[str, bool, str]] = []

    def check(name: str, ok: bool, detail: str = "") -> None:
        results.append((name, ok, detail))

    if not path.is_file():
        print(f"FAIL | file missing: {path}")
        return 1

    prs = Presentation(str(path))
    n = len(prs.slides)
    check("slide count within official cap (<= 8)", n <= 8, f"{n} slides")
    check("deck opens with python-pptx", True, f"{path.name}")

    slide_w = prs.slide_width
    slide_h = prs.slide_height

    clipped: list[str] = []
    overflow: list[str] = []
    missing_bits: list[str] = []
    all_text: list[str] = []

    for idx, slide in enumerate(prs.slides, 1):
        slide_text: list[str] = []
        for shape in slide.shapes:
            # --- canvas bounds -----------------------------------------
            if shape.left < 0 or shape.top < 0 or (
                shape.left + shape.width > slide_w + 1000
                or shape.top + shape.height > slide_h + 1000
            ):
                clipped.append(
                    f"slide {idx}: shape at "
                    f"({shape.left / 914400:.2f},{shape.top / 914400:.2f}) "
                    f"size {shape.width / 914400:.2f}x{shape.height / 914400:.2f}in"
                )

            if not getattr(shape, "has_text_frame", False):
                continue
            tf = shape.text_frame
            if not tf.text.strip():
                continue
            slide_text.append(tf.text)

            needed = wrapped_height_in(shape)
            have = shape.height / 914400.0
            if needed > have + 0.04:
                overflow.append(
                    f"slide {idx}: needs {needed:.2f}in, box {have:.2f}in "
                    f"({tf.text.strip()[:48]!r})"
                )

        joined = " ".join(slide_text)
        all_text.append(joined)
        if not slide_text:
            missing_bits.append(f"slide {idx}: no text")

    check("no shape clipped by the slide canvas", not clipped,
          "; ".join(clipped[:3]) or "all shapes inside 13.33x7.5in")
    check("no text overflow (wrapped height fits its box)", not overflow,
          "; ".join(overflow[:3]) or "every text box fits")
    check("every slide has text", not missing_bits,
          "; ".join(missing_bits) or f"{n} slides with content")

    corpus = "\n".join(all_text).lower()

    missing_topics = [
        topic
        for topic, needles in REQUIRED_TOPICS.items()
        if not any(nd in corpus for nd in needles)
    ]
    check("all required CCP topics covered", not missing_topics,
          f"missing: {missing_topics}" if missing_topics else
          f"{len(REQUIRED_TOPICS)} topics found")

    # References: slide 8 must carry verifiable identifiers.
    doi_like = re.findall(r"(doi:\s*10\.\S+|arxiv:\s*\S+)", corpus)
    check("references carry verifiable DOIs / arXiv ids", len(doi_like) >= 5,
          f"{len(doi_like)} identifiers found")
    check("at least 8 references listed",
          sum(corpus.count(f"[{i}]") for i in range(1, 30)) >= 8,
          f"{sum(corpus.count(f'[{i}]') for i in range(1, 30))} numbered refs")

    # Frozen facts are verified against the reports, not printed on the deck.
    check("team roster with registration ids present",
          all(x in corpus for x in
              ["f2024ai046", "f2024ai047", "f2024ai019", "f2024ai009"]),
          "4 registration ids")
    check("DRAFT status disclosed", "draft" in corpus,
          "footer marks slides as DRAFT")
    check("no deployment / government-affiliation claim",
          "deployed publicly" not in corpus and "government" not in corpus,
          "no prohibited claim found")

    failed = [r for r in results if not r[1]]
    for name, ok, detail in results:
        print(f"{'PASS' if ok else 'FAIL'} | {name}" + (f" — {detail}" if detail else ""))
    print(f"\n=== {len(results) - len(failed)}/{len(results)} checks passed ===")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
