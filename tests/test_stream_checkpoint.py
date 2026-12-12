import json

import numpy as np
import pytest

from quantile_regression import (
    CheckpointError,
    DuplicateUpdateError,
    QuantileBatch,
    QuantileLossStream,
    load_checkpoint,
    quantile_loss_batch,
)


def build_recovery_dataset():
    rng = np.random.default_rng(417519)
    n = 37
    quantiles = np.array([0.05, 0.25, 0.5, 0.75, 0.95])
    targets = rng.normal(scale=12.0, size=n)
    predictions = targets[:, None] + rng.normal(
        scale=4.0, size=(n, quantiles.size)
    )
    predictions[0, :] = targets[0]
    predictions[17, 2] = targets[17]
    predictions[36, :] = targets[36] + np.array(
        [0.0, 1e-12, -1e-12, 1e-10, 0.0]
    )
    sample_ids = [f"sample-{i:03d}" for i in range(n)]
    chunks = [(0, 10), (10, 22), (22, 30), (30, 37)]
    return predictions, targets, quantiles, sample_ids, chunks


def make_chunk_batch(dataset, index):
    predictions, targets, quantiles, sample_ids, chunks = dataset
    start, stop = chunks[index]
    return QuantileBatch(
        batch_id=f"chunk-{index}",
        predictions=predictions[start:stop],
        targets=targets[start:stop],
        quantiles=quantiles,
        sample_ids=sample_ids[start:stop],
    )


def concatenate_outcomes(outcomes):
    return {
        name: np.concatenate(
            [getattr(outcome.result, name) for outcome in outcomes], axis=0
        )
        for name in (
            "predictions",
            "residuals",
            "direction_states",
            "loss_terms",
            "gradients",
            "update_ids",
        )
    }


def test_uninterrupted_stream_matches_central_result():
    dataset = build_recovery_dataset()
    predictions, targets, quantiles, sample_ids, chunks = dataset
    stream = QuantileLossStream()
    outcomes = [stream.process_batch(make_chunk_batch(dataset, i)) for i in range(4)]
    joined = concatenate_outcomes(outcomes)
    central = quantile_loss_batch(
        predictions, targets, quantiles, sample_ids=sample_ids
    )

    np.testing.assert_array_equal(joined["update_ids"], central.update_ids)
    np.testing.assert_array_equal(joined["direction_states"], central.direction_states)
    np.testing.assert_allclose(joined["loss_terms"], central.loss_terms, atol=1e-15)
    np.testing.assert_allclose(joined["gradients"], central.gradients, atol=1e-15)
    total_cells = len(sample_ids) * quantiles.size
    assert stream.next_update_id == total_cells
    assert stream.committed_cell_count == total_cells
    assert stream.loss_sum == pytest.approx(central.total_loss, abs=1e-12)


def test_checkpoint_resume_and_tail_replay_are_exactly_once(tmp_path):
    dataset = build_recovery_dataset()
    predictions, targets, quantiles, sample_ids, chunks = dataset
    checkpoint_dir = tmp_path / "checkpoint"

    initial = QuantileLossStream(checkpoint_dir=checkpoint_dir)
    initial_outcomes = [
        initial.process_batch(make_chunk_batch(dataset, i)) for i in range(3)
    ]
    checkpoint_file = checkpoint_dir / "quantile-regression-checkpoint.json"
    assert checkpoint_file.exists()
    checkpoint_payload = json.loads(checkpoint_file.read_text(encoding="utf-8"))
    assert checkpoint_payload["schema"] == "quantile-regression-checkpoint-v1"

    recovered = load_checkpoint(checkpoint_file)
    assert recovered.resume_count == 1

    replay_outcomes = [
        recovered.process_batch(make_chunk_batch(dataset, i)) for i in range(3)
    ]
    assert all(outcome.replayed for outcome in replay_outcomes)
    assert all(outcome.new_cell_count == 0 for outcome in replay_outcomes)
    assert all(
        outcome.duplicate_cell_count
        == (chunks[i][1] - chunks[i][0]) * quantiles.size
        for i, outcome in enumerate(replay_outcomes)
    )
    for original, replay in zip(initial_outcomes, replay_outcomes):
        np.testing.assert_array_equal(
            replay.result.update_ids, original.result.update_ids
        )
        np.testing.assert_allclose(
            replay.result.loss_terms, original.result.loss_terms
        )

    state_before_tail = recovered.state_summary()
    tail_batch = make_chunk_batch(dataset, 3)

    # An attempt that is computed but lost before the checkpoint commit leaves
    # no durable ledger entry.  Recomputing it from the loaded checkpoint must
    # produce the same IDs and contributions as the uninterrupted run.
    lost_attempt = quantile_loss_batch(
        tail_batch.predictions,
        tail_batch.targets,
        tail_batch.quantiles,
        sample_ids=tail_batch.sample_ids,
        start_update_id=recovered.next_update_id,
    )
    assert lost_attempt.update_ids[0, 0] == sum(
        stop - start for start, stop in chunks[:3]
    ) * quantiles.size

    tail_outcome = recovered.process_batch(tail_batch)
    assert not tail_outcome.replayed
    assert tail_outcome.new_cell_count == (chunks[3][1] - chunks[3][0]) * quantiles.size
    np.testing.assert_array_equal(
        tail_outcome.result.update_ids, lost_attempt.update_ids
    )

    # The durable tail is redelivered after recovery.  It must be recognized as
    # a replay and must not add the tail loss or update IDs a second time.
    tail_replay = recovered.process_batch(tail_batch)
    assert tail_replay.replayed
    assert tail_replay.new_cell_count == 0
    assert tail_replay.duplicate_cell_count == tail_outcome.result.cell_count
    assert recovered.state_summary()["next_update_id"] == (
        state_before_tail["next_update_id"] + tail_outcome.result.cell_count
    )
    assert recovered.loss_sum == pytest.approx(
        initial.loss_sum + tail_outcome.result.total_loss, abs=1e-12
    )

    all_outcomes = replay_outcomes + [tail_outcome]
    joined = concatenate_outcomes(all_outcomes)
    central = quantile_loss_batch(
        predictions, targets, quantiles, sample_ids=sample_ids
    )
    np.testing.assert_array_equal(joined["update_ids"], central.update_ids)
    np.testing.assert_array_equal(joined["direction_states"], central.direction_states)
    np.testing.assert_allclose(joined["loss_terms"], central.loss_terms, atol=1e-15)
    np.testing.assert_allclose(joined["gradients"], central.gradients, atol=1e-15)

    reloaded_again = load_checkpoint(checkpoint_file)
    assert reloaded_again.next_update_id == recovered.next_update_id
    assert reloaded_again.loss_sum == recovered.loss_sum
    assert len(reloaded_again.processed_keys) == len(sample_ids) * quantiles.size


def test_empty_batch_does_not_consume_update_numbers(tmp_path):
    stream = QuantileLossStream(checkpoint_dir=tmp_path)
    empty = QuantileBatch("empty", [], [], [0.2, 0.8])
    outcome = stream.process_batch(empty)
    assert outcome.status == "committed"
    assert outcome.new_cell_count == 0
    assert outcome.next_update_id == 0
    replay = stream.process_batch(empty)
    assert replay.status == "replayed"
    assert replay.next_update_id == 0
    loaded = load_checkpoint((tmp_path / "quantile-regression-checkpoint.json"))
    assert loaded.next_update_id == 0


def test_duplicate_sample_quantile_identity_is_rejected(tmp_path):
    stream = QuantileLossStream(checkpoint_dir=tmp_path)
    first = QuantileBatch(
        "first", [[1.0]], [1.0], [0.5], sample_ids=["same-sample"]
    )
    second = QuantileBatch(
        "second", [[2.0]], [1.0], [0.5], sample_ids=["same-sample"]
    )
    stream.process_batch(first)
    with pytest.raises(DuplicateUpdateError):
        stream.process_batch(second)
    assert stream.next_update_id == 1


def test_same_batch_id_with_changed_payload_is_rejected(tmp_path):
    stream = QuantileLossStream(checkpoint_dir=tmp_path)
    stream.process_batch(
        QuantileBatch("b", [[1.0]], [1.0], [0.5], sample_ids=["s"])
    )
    changed = QuantileBatch("b", [[2.0]], [1.0], [0.5], sample_ids=["s"])
    with pytest.raises(CheckpointError):
        stream.process_batch(changed)


def test_cli_json_checkpoint_roundtrip(tmp_path, monkeypatch):
    from quantile_regression.cli import main

    input_path = tmp_path / "batch.json"
    output_path = tmp_path / "out.jsonl"
    checkpoint_dir = tmp_path / "cp"
    input_path.write_text(
        json.dumps(
            {
                "quantiles": [0.1, 0.5, 0.9],
                "sample_ids": ["cli-0", "cli-1"],
                "targets": [0.0, 2.0],
                "predictions": [[0.1, 0.0, -0.2], [1.5, 2.0, 2.5]],
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    exit_code = main(
        [
            "loss",
            "--input",
            str(input_path),
            "--output",
            str(output_path),
            "--checkpoint-dir",
            str(checkpoint_dir),
        ]
    )
    assert exit_code == 0
    lines = output_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    payload = json.loads(lines[0])
    assert payload["stream_status"] == "committed"
    assert payload["next_update_id"] == 6
    assert len(payload["records"]) == 6
