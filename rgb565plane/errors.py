"""Stable error codes for the RGB565 A1 batch codec."""

from __future__ import annotations

from typing import Any


class RGB565PlaneError(Exception):
    code = "rgb565_plane_error"

    def __init__(self, message: str, *, details: dict[str, Any] | None = None):
        super().__init__(message)
        self.message = message
        self.details = details or {}

    def to_dict(self) -> dict[str, Any]:
        return {"code": self.code, "message": self.message, "details": self.details}


class FrameValidationError(RGB565PlaneError):
    code = "invalid_frame"


class BundleFormatError(RGB565PlaneError):
    code = "invalid_bundle"


class FrameDecodeError(RGB565PlaneError):
    code = "frame_decode_failed"

    def __init__(
        self,
        code: str,
        message: str,
        *,
        frame_id: str | None = None,
        frame_index: int | None = None,
        details: dict[str, Any] | None = None,
    ):
        super().__init__(message, details=details)
        self.code = code
        self.frame_id = frame_id
        self.frame_index = frame_index

    def failure_dict(self) -> dict[str, Any]:
        result = {
            "ok": False,
            "code": self.code,
            "reason": self.message,
            "frame_id": self.frame_id,
            "frame_index": self.frame_index,
        }
        if self.details:
            result["details"] = self.details
        return result


class NativeBackendError(RGB565PlaneError):
    code = "native_backend_unavailable"
