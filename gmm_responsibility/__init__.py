"""Source-tree import shim for the package under ``python/``.

Installed wheels use ``python/gmm_responsibility`` directly. This shim lets
``import gmm_responsibility`` and ``python -m gmm_responsibility`` work from a
fresh checkout before installation, without duplicating the implementation.
"""

from __future__ import annotations

from pathlib import Path

_implementation = Path(__file__).resolve().parent.parent / "python" / "gmm_responsibility"
__path__ = [str(_implementation)]
_source = _implementation / "__init__.py"
exec(compile(_source.read_text(encoding="utf-8"), str(_source), "exec"), globals())
