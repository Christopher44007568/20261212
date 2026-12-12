"""ctypes binding for the optional C11 hot kernel."""

from __future__ import annotations

import ctypes
import os
import shutil
import subprocess
from pathlib import Path

from .errors import NativeBackendError

ROOT = Path(__file__).resolve().parents[1]
LIBRARY_PATH = ROOT / "lib" / "librgb565plane.so"

_library: ctypes.CDLL | None = None


def build_library() -> Path:
    """Build the shared kernel with make if the binary is absent."""
    if LIBRARY_PATH.exists():
        return LIBRARY_PATH
    LIBRARY_PATH.parent.mkdir(parents=True, exist_ok=True)

    build_env = os.environ.copy()
    path_entries = build_env.get("PATH", "").split(os.pathsep)
    path_entries.extend(
        [
            "/home/hj/.local/bin",
            str(Path.home() / ".local" / "bin"),
            "/usr/local/bin",
            "/usr/bin",
            "/bin",
        ]
    )
    build_env["PATH"] = os.pathsep.join(dict.fromkeys(entry for entry in path_entries if entry))

    try:
        subprocess.run(
            ["make", "-C", str(ROOT), "lib"],
            check=True,
            capture_output=True,
            text=True,
            timeout=120,
            env=build_env,
        )
    except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
        make_detail = getattr(exc, "stderr", "") or str(exc)
        compiler = shutil.which("cc", path=build_env["PATH"]) or shutil.which(
            "gcc", path=build_env["PATH"]
        )
        if compiler is None and Path("/home/hj/.local/bin/cc").is_executable():
            compiler = "/home/hj/.local/bin/cc"
        if compiler is None:
            raise NativeBackendError(
                "could not build the C11 RGB565 A1 kernel",
                details={"library": str(LIBRARY_PATH), "make_output": make_detail[-4000:]},
            ) from exc
        try:
            subprocess.run(
                [
                    compiler,
                    "-O3",
                    "-std=c11",
                    "-Wall",
                    "-Wextra",
                    "-Wpedantic",
                    "-fPIC",
                    "-shared",
                    str(ROOT / "src" / "rgb565plane.c"),
                    "-o",
                    str(LIBRARY_PATH),
                ],
                check=True,
                capture_output=True,
                text=True,
                timeout=120,
                env=build_env,
            )
        except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired) as direct_exc:
            detail = getattr(direct_exc, "stderr", "") or str(direct_exc)
            raise NativeBackendError(
                "could not build the C11 RGB565 A1 kernel",
                details={
                    "library": str(LIBRARY_PATH),
                    "make_output": make_detail[-2000:],
                    "direct_build_output": detail[-4000:],
                },
            ) from direct_exc
    if not LIBRARY_PATH.exists():
        raise NativeBackendError(
            "make completed without producing librgb565plane.so",
            details={"library": str(LIBRARY_PATH)},
        )
    return LIBRARY_PATH


def load_library() -> ctypes.CDLL:
    global _library
    if _library is not None:
        return _library
    if os.environ.get("RGB565PLANE_DISABLE_NATIVE") == "1":
        raise NativeBackendError("native backend disabled by RGB565PLANE_DISABLE_NATIVE")
    path = build_library()
    try:
        library = ctypes.CDLL(str(path))
    except OSError as exc:
        raise NativeBackendError(
            "could not load librgb565plane.so", details={"path": str(path), "error": str(exc)}
        ) from exc

    uint8_pointer = ctypes.POINTER(ctypes.c_uint8)
    library.r565ap_version.restype = ctypes.c_int
    library.r565ap_pack_rgba.argtypes = [
        uint8_pointer,
        ctypes.c_size_t,
        uint8_pointer,
        ctypes.c_size_t,
        uint8_pointer,
        ctypes.c_size_t,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_int,
    ]
    library.r565ap_pack_rgba.restype = ctypes.c_int
    library.r565ap_restore_rgba.argtypes = [
        uint8_pointer,
        ctypes.c_size_t,
        uint8_pointer,
        ctypes.c_size_t,
        uint8_pointer,
        ctypes.c_size_t,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_int,
        ctypes.c_int,
    ]
    library.r565ap_restore_rgba.restype = ctypes.c_int
    _library = library
    return library


def native_version() -> int:
    return int(load_library().r565ap_version())
