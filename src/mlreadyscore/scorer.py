"""
Main scoring engine for mlreadyscore.

This module provides the `check()` function — the primary entry point
for the library — and the `ReadinessReport` class that holds results.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Any, Optional, Union

import pandas as pd

from .checks import (
    check_cardinality,
    check_constants,
    check_correlation,
    check_duplicates,
    check_imbalance,
    check_missing,
    check_outliers,
    check_size,
    check_types,
)


class ReadinessReport:
    """Holds the full ML readiness report for a dataset.

    Attributes:
        score:       Overall readiness score (0-100).
        grade:       Letter grade (A+ to F).
        issues:      All issues found across all checks.
        suggestions: All actionable suggestions.
        checks:      List of individual check results.
        summary:     Short human-readable summary.
    """

    def __init__(self, checks: list[dict[str, Any]], dataset_info: dict):
        self.checks = checks
        self.dataset_info = dataset_info

        # Calculate weighted score
        total_weight = sum(c["weight"] for c in checks)
        if total_weight > 0:
            self.score = round(
                sum(c["score"] * c["weight"] for c in checks) / total_weight, 1
            )
        else:
            self.score = 0.0

        self.grade = self._calculate_grade(self.score)

        # Collect all issues and suggestions
        self.issues = []
        self.suggestions = []
        for c in checks:
            self.issues.extend(c["issues"])
            self.suggestions.extend(c["suggestions"])

        self.summary = self._build_summary()

    # ----- Public Methods -----

    def to_dict(self) -> dict[str, Any]:
        """Export the full report as a dictionary."""
        return {
            "score": self.score,
            "grade": self.grade,
            "summary": self.summary,
            "dataset_info": self.dataset_info,
            "issues_count": len(self.issues),
            "issues": self.issues,
            "suggestions": self.suggestions,
            "checks": self.checks,
        }

    def to_json(self, indent: int = 2) -> str:
        """Export the full report as a JSON string."""
        return json.dumps(self.to_dict(), indent=indent, default=str)

    def save(self, path: Union[str, Path]) -> None:
        """Save the report to a JSON file."""
        path = Path(path)
        path.write_text(self.to_json(), encoding="utf-8")

    # ----- Display -----

    def __repr__(self) -> str:
        return f"ReadinessReport(score={self.score}, grade='{self.grade}')"

    def __str__(self) -> str:
        return self._format_report()

    def _format_report(self) -> str:
        """Build a beautiful terminal-friendly report."""
        rows = self.dataset_info.get("rows", "?")
        cols = self.dataset_info.get("columns", "?")

        lines = [
            "",
            "=" * 60,
            "   ML READINESS REPORT",
            "=" * 60,
            f"   Dataset:  {rows} rows × {cols} columns",
            f"   Score:    {self.score} / 100  ({self.grade})",
            "-" * 60,
            "",
        ]

        # Individual check scores
        lines.append("   CHECK SCORES:")
        lines.append("   " + "-" * 44)
        for c in self.checks:
            bar = self._score_bar(c["score"])
            lines.append(f"   {c['name']:<24} {bar}  {c['score']:>5.1f}")
        lines.append("")

        # Issues
        if self.issues:
            lines.append(f"   ISSUES FOUND ({len(self.issues)}):")
            lines.append("   " + "-" * 44)
            for i, issue in enumerate(self.issues, 1):
                lines.append(f"   {i:>2}. {issue}")
            lines.append("")

        # Suggestions
        if self.suggestions:
            lines.append(f"   SUGGESTIONS ({len(self.suggestions)}):")
            lines.append("   " + "-" * 44)
            for i, sug in enumerate(self.suggestions, 1):
                lines.append(f"   {i:>2}. {sug}")
            lines.append("")

        # Verdict
        lines.append("   " + "-" * 44)
        lines.append(f"   VERDICT: {self.summary}")
        lines.append("=" * 60)
        lines.append("")

        return "\n".join(lines)

    # ----- Private Helpers -----

    @staticmethod
    def _calculate_grade(score: float) -> str:
        """Convert numeric score to letter grade."""
        if score >= 95:
            return "A+"
        elif score >= 90:
            return "A"
        elif score >= 85:
            return "A-"
        elif score >= 80:
            return "B+"
        elif score >= 75:
            return "B"
        elif score >= 70:
            return "B-"
        elif score >= 65:
            return "C+"
        elif score >= 60:
            return "C"
        elif score >= 55:
            return "C-"
        elif score >= 50:
            return "D+"
        elif score >= 45:
            return "D"
        elif score >= 40:
            return "D-"
        else:
            return "F"

    def _build_summary(self) -> str:
        """Generate a one-line summary based on the score."""
        if self.score >= 90:
            return "Excellent! Your data is ML-ready. Go build your model!"
        elif self.score >= 75:
            return "Good shape! Fix a few issues and you're ready for ML."
        elif self.score >= 60:
            return "Needs work. Address the suggestions before training models."
        elif self.score >= 40:
            return "Significant issues. Major data cleaning required first."
        else:
            return "Not ready. This dataset needs serious preprocessing."

    @staticmethod
    def _score_bar(score: float, width: int = 15) -> str:
        """Create a text-based progress bar."""
        filled = int(score / 100 * width)
        empty = width - filled
        return "[" + "#" * filled + "." * empty + "]"


# ---------------------------------------------------------------------------
# Main Entry Point
# ---------------------------------------------------------------------------

def check(
    data: Union[str, Path, pd.DataFrame],
    target: Optional[str] = None,
) -> ReadinessReport:
    """Check how ready a dataset is for Machine Learning.

    Args:
        data:   Path to a CSV file, or a pandas DataFrame.
        target: Name of the target/label column.
                If not specified, the library will try to guess it.

    Returns:
        ReadinessReport with score, issues, and suggestions.

    Examples:
        >>> report = check("titanic.csv")
        >>> print(report.score)
        72.5

        >>> report = check(df, target="survived")
        >>> print(report)

        >>> report.to_dict()
        >>> report.save("report.json")
    """
    # Load data
    if isinstance(data, (str, Path)):
        path = Path(data)
        if not path.exists():
            raise FileNotFoundError(f"File not found: {path}")

        suffix = path.suffix.lower()
        if suffix == ".csv":
            df = pd.read_csv(path)
        elif suffix in (".xls", ".xlsx"):
            df = pd.read_excel(path)
        elif suffix == ".tsv":
            df = pd.read_csv(path, sep="\t")
        elif suffix == ".json":
            df = pd.read_json(path)
        elif suffix == ".parquet":
            df = pd.read_parquet(path)
        else:
            raise ValueError(
                f"Unsupported file format: '{suffix}'. "
                f"Use .csv, .xlsx, .tsv, .json, or .parquet"
            )
    elif isinstance(data, pd.DataFrame):
        df = data.copy()
    else:
        raise TypeError(
            f"Expected file path or DataFrame, got {type(data).__name__}"
        )

    if df.empty:
        raise ValueError("Dataset is empty — nothing to check.")

    # Warn if an explicit target was given but doesn't exist in the data.
    if target is not None and target not in df.columns:
        warnings.warn(
            f"target='{target}' not found in columns {df.columns.tolist()}; "
            f"target-aware checks will be skipped.",
            UserWarning,
            stacklevel=2,
        )

    # Dataset info
    dataset_info = {
        "rows": df.shape[0],
        "columns": df.shape[1],
        "column_names": df.columns.tolist(),
        "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
        "target": target,
        "memory_mb": round(df.memory_usage(deep=True).sum() / 1024 / 1024, 2),
    }

    # Run all checks
    results = [
        check_size(df),
        check_missing(df),
        check_duplicates(df),
        check_types(df),
        check_outliers(df),
        check_correlation(df, target=target),
        check_imbalance(df, target=target),
        check_constants(df),
        check_cardinality(df),
    ]

    return ReadinessReport(checks=results, dataset_info=dataset_info)
