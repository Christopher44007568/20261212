"""Exact sample-proportion checking reference and CLI package."""

from .reference import Auditor, analyze_jsonl, analyze_scenario

__all__ = ["Auditor", "analyze_jsonl", "analyze_scenario", "build_report"]
__version__ = "1.0.0"
