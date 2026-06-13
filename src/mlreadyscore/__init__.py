"""
mlreadyscore - ML Readiness Score for Any Dataset
==================================================

Give any CSV or DataFrame a readiness score from 0-100,
telling you how ready your data is for Machine Learning.

Quick Start:
    >>> from mlreadyscore import check
    >>> report = check("data.csv")
    >>> print(report)

    >>> import pandas as pd
    >>> df = pd.read_csv("data.csv")
    >>> report = check(df, target="price")
    >>> print(report.score)
    >>> print(report.suggestions)

Author: Your Name
License: MIT
"""

__version__ = "0.1.0"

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
from .scorer import ReadinessReport, check

__all__ = [
    "check",
    "ReadinessReport",
    "check_missing",
    "check_duplicates",
    "check_outliers",
    "check_imbalance",
    "check_correlation",
    "check_types",
    "check_constants",
    "check_cardinality",
    "check_size",
]
