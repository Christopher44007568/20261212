"""Strict independent reference for canonical unsigned LEB128/u64.

This module is intentionally simple and uses Python integers. It is the oracle
for the C implementation and defines the same offset conventions.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

U64_MAX = (1 << 64) - 1
MAX_BYTES = 10


class VarintError(ValueError):
    def __init__(self, kind: str, offset: int, message: str):
        super().__init__(message)
        self.kind = kind
        self.offset = offset


def encode_one(value: int) -> bytes:
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError("value must be an integer")
    if value < 0 or value > U64_MAX:
        raise ValueError("value is outside uint64 range")

    encoded = bytearray()
    while True:
        byte = value & 0x7F
        value >>= 7
        if value:
            byte |= 0x80
        encoded.append(byte)
        if not value:
            return bytes(encoded)


def encoded_length(value: int) -> int:
    return len(encode_one(value))


@dataclass(frozen=True)
class DecodedRecord:
    value: int
    start: int
    end: int
    length: int
    canonical: bool = True


def decode_one(data: bytes, position: int = 0) -> DecodedRecord:
    if position < 0 or position > len(data):
        raise VarintError("invalid_argument", position, "position outside buffer")

    value = 0
    shift = 0
    i = 0

    while True:
        relative = position + i
        if relative >= len(data):
            raise VarintError("truncated_tail", relative, "continuation tail ends before a terminator")

        byte = data[relative]
        value |= (byte & 0x7F) << shift

        if not (byte & 0x80):
            length = i + 1
            payload = byte & 0x7F

            if length == MAX_BYTES:
                if payload > 1:
                    raise VarintError(
                        "value_overflow", relative, "tenth payload bit exceeds uint64"
                    )
                if payload == 0:
                    raise VarintError(
                        "non_canonical", relative, "ten-byte form has a zero highest group"
                    )
            elif length > 1 and payload == 0:
                raise VarintError(
                    "non_canonical", relative, "shortest form has a zero highest group"
                )

            return DecodedRecord(value, position, relative + 1, length, True)

        if i == MAX_BYTES - 1:
            raise VarintError(
                "too_long", relative, "varint exceeds the ten-byte uint64 limit"
            )

        i += 1
        shift += 7


def decode_batch(data: bytes) -> dict[str, Any]:
    records: list[DecodedRecord] = []
    position = 0

    while position < len(data):
        try:
            record = decode_one(data, position)
        except VarintError as error:
            return {
                "ok": False,
                "accepted": len(records),
                "consumed": position,
                "first_bad_start": position,
                "first_bad_offset": error.offset,
                "error": error.kind,
                "records": [_record_dict(record) for record in records],
            }

        records.append(record)
        position = record.end

    return {
        "ok": True,
        "accepted": len(records),
        "consumed": len(data),
        "first_bad_start": None,
        "first_bad_offset": None,
        "error": "ok",
        "records": [_record_dict(record) for record in records],
    }


def _record_dict(record: DecodedRecord) -> dict[str, Any]:
    return {
        "value": record.value,
        "start": record.start,
        "end": record.end,
        "length": record.length,
        "canonical": record.canonical,
        "range": [record.start, record.end],
    }


def noncanonical_forms(value: int) -> list[bytes]:
    """Return representative same-value encodings that must be rejected."""
    canonical = encode_one(value)
    forms: list[bytes] = []

    # Append a zero high group by turning the old final byte into a
    # continuation byte and adding a zero terminator.
    if len(canonical) < MAX_BYTES:
        padded = bytearray(canonical)
        padded[-1] |= 0x80
        padded.append(0x00)
        forms.append(bytes(padded))

    # Add two zero high groups where the ten-byte limit permits it.
    if len(canonical) + 1 < MAX_BYTES:
        padded = bytearray(canonical)
        padded[-1] |= 0x80
        padded.append(0x80)
        padded.append(0x00)
        forms.append(bytes(padded))

    return forms
