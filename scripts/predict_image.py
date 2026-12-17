"""Predict supported road-damage classes present in one image.

Example::

    python scripts/predict_image.py \
        --run reports/experiments/runs/mobilenet_v2_seed20241208 \
        --image path/to/road.jpg
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from paveguard.classification.predict import (  # noqa: E402
    load_saved_model,
    load_thresholds,
    predict_image,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--image", type=Path, required=True)
    args = parser.parse_args()

    run_info = json.loads((args.run / "run.json").read_text(encoding="utf-8"))
    image_size = int(run_info["config"]["image_size"])
    model = load_saved_model(args.run / "model.keras")
    thresholds = load_thresholds(args.run)
    start = time.perf_counter()
    result = predict_image(
        model, args.image, thresholds, image_size=image_size
    )
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    result["inference_ms"] = round(elapsed_ms, 2)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
