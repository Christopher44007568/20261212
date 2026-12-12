from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from segmentation_loss import dice_loss


payload = json.loads(Path("examples/batch.json").read_text(encoding="utf-8"))
result = dice_loss(
    np.asarray(payload["predictions"]),
    np.asarray(payload["targets"]),
    image_ids=payload["image_ids"],
    smooth=payload["smooth"],
)

for record in result.records():
    print(
        record["image_id"],
        f"loss={record['loss']:.6f}",
        f"valid={record['valid_pixels']}",
        f"denominator={record['denominator']}",
        record["denominator_status"],
    )
