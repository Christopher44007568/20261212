from __future__ import annotations

import numpy as np

from minv_sqrt import (
    BlockAssembler,
    BlockConflictError,
    MissingTailError,
    matrix_inverse_sqrt,
)


def spd_matrix(n: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    factor = rng.normal(size=(n, n))
    return factor @ factor.T + np.eye(n)


def test_chunk_count_order_and_empty_tail_preserve_identity() -> None:
    matrix = spd_matrix(13, 51)
    reference = matrix_inverse_sqrt(matrix)
    first = BlockAssembler(13)
    for start, stop in [(10, 13), (0, 4), (7, 10), (4, 7)]:
        first.add_block(matrix[start:stop], start=start, stop=stop)
    first.add_empty("empty-tail-guard", 13, 13)
    first_result = first.finalize()
    second = BlockAssembler(13)
    second.add_block(matrix[:5], start=0, stop=5)
    second.add_block(matrix[5:], start=5, stop=13)
    second_result = second.finalize()
    assert first_result.matrix_identity == second_result.matrix_identity == reference.matrix_identity
    assert np.array_equal(first_result.transform.data, second_result.transform.data)
    assert first_result.empty_chunks_retained == ("empty-tail-guard",)
    assert first_result.canonical_tail_range == (10, 13)
    assert first_result.tail_complete


def test_duplicate_deliveries_are_idempotent() -> None:
    matrix = spd_matrix(9, 52)
    assembler = BlockAssembler(9)
    assembler.add_block(matrix[:4], start=0, stop=4, block_id="head")
    assembler.add_block(matrix[:4], start=0, stop=4, block_id="head")
    assembler.add_block(matrix[4:], start=4, stop=9, block_id="tail")
    assembler.add_block(matrix[4:], start=4, stop=9, block_id="tail-copy")
    result = assembler.finalize()
    assert result.duplicate_deliveries == 2
    reference = matrix_inverse_sqrt(matrix)
    assert result.matrix_identity == reference.matrix_identity
    assert np.allclose(result.transform.data, reference.transform.data, rtol=0.0, atol=1e-12)


def test_missing_tail_raises() -> None:
    matrix = spd_matrix(7, 53)
    assembler = BlockAssembler(7)
    assembler.add_block(matrix[:4], start=0, stop=4)
    try:
        assembler.finalize()
    except MissingTailError:
        pass
    else:
        raise AssertionError("finalize accepted an incomplete tail")


def test_non_divisible_tail_is_included() -> None:
    matrix = spd_matrix(10, 54)
    assembler = BlockAssembler(10)
    for start in range(0, 10, 3):
        stop = min(start + 3, 10)
        assembler.add_block(matrix[start:stop], start=start, stop=stop)
    result = assembler.finalize()
    assert result.tail_complete
    assert result.canonical_tail_range == (9, 10)
    assert result.matrix_identity == matrix_inverse_sqrt(matrix).matrix_identity


def test_new_generation_does_not_inherit_old_block_state() -> None:
    first = spd_matrix(8, 55)
    second = spd_matrix(8, 56)
    assembler = BlockAssembler(8, generation="g1")
    assembler.add_block(first[:4], start=0, stop=4)
    assembler.add_block(second, start=0, stop=8, generation="g2")
    result = assembler.finalize()
    assert result.generation == "g2"
    assert result.matrix_identity == matrix_inverse_sqrt(second).matrix_identity
    assert np.allclose(
        result.transform.data,
        matrix_inverse_sqrt(second).transform.data,
        rtol=0.0,
        atol=1e-12,
    )


def test_overlapping_conflict_is_rejected() -> None:
    matrix = spd_matrix(6, 57)
    assembler = BlockAssembler(6)
    assembler.add_block(matrix[:3], start=0, stop=3)
    try:
        assembler.add_block(matrix[:3] + 1.0, start=0, stop=3)
    except BlockConflictError:
        pass
    else:
        raise AssertionError("conflicting duplicate did not fail")

