from __future__ import annotations

import json

import numpy as np

from segmentation_loss.cli import main


def test_dense_json_and_jsonl_cli(tmp_path):
    input_path = tmp_path / "batch.json"
    output_path = tmp_path / "result.jsonl"
    input_path.write_text(
        json.dumps(
            {
                "image_ids": ["empty", "single", "tail"],
                "smooth": 1.0,
                "predictions": [
                    [[0.2, 0.2], [0.2, 0.2]],
                    [[0.8, 0.1], [0.1, 0.1]],
                    [[0.3, 0.3], [0.3, 0.9]],
                ],
                "targets": [
                    [[0.0, 0.0], [0.0, 0.0]],
                    [[1.0, 0.0], [0.0, 0.0]],
                    [[0.0, 0.0], [0.0, 1.0]],
                ],
            }
        ),
        encoding="utf-8",
    )
    assert main(["loss", "--input", str(input_path), "--output", str(output_path)]) == 0
    rows = [json.loads(line) for line in output_path.read_text().splitlines()]
    assert [row["image_id"] for row in rows] == ["empty", "single", "tail"]
    assert rows[0]["denominator_status"] == "per_image_empty_target"
    assert len(rows[1]["spatial_gradient"]) == 4
    assert rows[-1]["gradient_shape"] == [2, 2]


def test_sharded_json_cli(tmp_path):
    input_path = tmp_path / "shards.json"
    output_path = tmp_path / "result.json"
    payload = {
        "shards": [
            {
                "images": [
                    {
                        "image_id": "tail",
                        "order": 0,
                        "shape": [2],
                        "pixel_indices": [0, 1],
                        "predictions": [0.25, 0.75],
                        "targets": [0.0, 1.0],
                    }
                ]
            }
        ]
    }
    input_path.write_text(json.dumps(payload), encoding="utf-8")
    assert main(["loss", "--input", str(input_path), "--output", str(output_path)]) == 0
    result = json.loads(output_path.read_text())
    assert result["image_ids"] == ["tail"]
    assert result["stats"]["identity_checked"]
    assert np.asarray(result["gradients"]).shape == (1, 2)
