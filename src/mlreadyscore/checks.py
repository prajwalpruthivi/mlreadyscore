"""
Individual data quality checks for ML readiness.

Each check function returns a dict with:
    - name: str          → check name
    - score: float       → 0-100 (100 = perfect)
    - weight: float      → importance weight for final score
    - issues: list[str]  → human-readable issues found
    - suggestions: list[str] → actionable fix suggestions
    - details: dict      → raw data for programmatic access
"""

from __future__ import annotations

import math
import re
from typing import Any, Optional

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# 1. Missing Values Check
# ---------------------------------------------------------------------------

def check_missing(df: pd.DataFrame) -> dict[str, Any]:
    """Check for missing/null values across all columns.

    Scoring:
        100 = no missing values
        Penalty scales with % of total missing cells
    """
    total_cells = df.shape[0] * df.shape[1]
    if total_cells == 0:
        return _result("Missing Values", 100, 0.20, [], [], {})

    missing_per_col = df.isnull().sum()
    cols_with_missing = missing_per_col[missing_per_col > 0]
    total_missing = int(cols_with_missing.sum())
    missing_pct = (total_missing / total_cells) * 100

    issues = []
    suggestions = []
    details = {
        "total_missing": total_missing,
        "total_cells": total_cells,
        "missing_pct": round(missing_pct, 2),
        "columns": {},
    }

    for col in cols_with_missing.index:
        col_missing = int(missing_per_col[col])
        col_pct = round((col_missing / df.shape[0]) * 100, 1)
        details["columns"][col] = {
            "missing_count": col_missing,
            "missing_pct": col_pct,
        }

        if col_pct > 70:
            issues.append(f"'{col}' has {col_pct}% missing — nearly useless")
            suggestions.append(f"DROP column '{col}' (>{col_pct}% missing)")
        elif col_pct > 30:
            issues.append(f"'{col}' has {col_pct}% missing — significant gaps")
            suggestions.append(
                f"IMPUTE '{col}' with median/mode or use advanced imputation"
            )
        elif col_pct > 5:
            issues.append(f"'{col}' has {col_pct}% missing")
            suggestions.append(f"IMPUTE '{col}' with mean/median/mode")
        elif col_pct > 0:
            issues.append(f"'{col}' has {col_pct}% missing (minor)")

    # Score: 100 minus penalty
    score = max(0, 100 - (missing_pct * 3))
    return _result("Missing Values", score, 0.20, issues, suggestions, details)


# ---------------------------------------------------------------------------
# 2. Duplicate Rows Check
# ---------------------------------------------------------------------------

def check_duplicates(df: pd.DataFrame) -> dict[str, Any]:
    """Check for duplicate rows in the dataset."""
    n_rows = len(df)
    if n_rows == 0:
        return _result("Duplicate Rows", 100, 0.10, [], [], {})

    n_duplicates = int(df.duplicated().sum())
    dup_pct = round((n_duplicates / n_rows) * 100, 2)

    issues = []
    suggestions = []
    details = {
        "duplicate_rows": n_duplicates,
        "total_rows": n_rows,
        "duplicate_pct": dup_pct,
    }

    if dup_pct > 20:
        issues.append(f"{n_duplicates} duplicate rows ({dup_pct}%) — severe")
        suggestions.append("DROP duplicates with df.drop_duplicates()")
    elif dup_pct > 5:
        issues.append(f"{n_duplicates} duplicate rows ({dup_pct}%)")
        suggestions.append("REVIEW and drop duplicates if not intentional")
    elif n_duplicates > 0:
        issues.append(f"{n_duplicates} duplicate rows ({dup_pct}%) — minor")

    score = max(0, 100 - (dup_pct * 2.5))
    return _result("Duplicate Rows", score, 0.10, issues, suggestions, details)


# ---------------------------------------------------------------------------
# 3. Outlier Detection Check
# ---------------------------------------------------------------------------

def check_outliers(df: pd.DataFrame) -> dict[str, Any]:
    """Detect outliers in numerical columns using IQR method."""
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()

    if not numeric_cols:
        return _result("Outliers", 100, 0.15, [], [], {"numeric_columns": 0})

    issues = []
    suggestions = []
    details = {"columns": {}, "numeric_columns": len(numeric_cols)}
    total_outlier_pct = 0

    for col in numeric_cols:
        series = df[col].dropna()
        if len(series) < 4:
            continue

        q1 = series.quantile(0.25)
        q3 = series.quantile(0.75)
        iqr = q3 - q1

        if iqr == 0:
            continue

        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        outliers = series[(series < lower) | (series > upper)]
        outlier_pct = round((len(outliers) / len(series)) * 100, 1)

        details["columns"][col] = {
            "outlier_count": len(outliers),
            "outlier_pct": outlier_pct,
            "lower_bound": round(float(lower), 4),
            "upper_bound": round(float(upper), 4),
        }

        total_outlier_pct += outlier_pct

        if outlier_pct > 10:
            issues.append(f"'{col}' has {outlier_pct}% outliers — heavy")
            suggestions.append(
                f"CLIP or TRANSFORM '{col}' (log transform or winsorize)"
            )
        elif outlier_pct > 3:
            issues.append(f"'{col}' has {outlier_pct}% outliers")
            suggestions.append(f"REVIEW outliers in '{col}' — clip if needed")

    avg_outlier_pct = (
        total_outlier_pct / len(numeric_cols) if numeric_cols else 0
    )
    score = max(0, 100 - (avg_outlier_pct * 3))
    return _result("Outliers", score, 0.15, issues, suggestions, details)


# ---------------------------------------------------------------------------
# 4. Class Imbalance Check (for classification targets)
# ---------------------------------------------------------------------------

def check_imbalance(
    df: pd.DataFrame, target: Optional[str] = None
) -> dict[str, Any]:
    """Check class imbalance in the target column."""
    if target is None:
        target = _guess_target(df)

    if target is None or target not in df.columns:
        return _result(
            "Class Imbalance", 100, 0.05, [], [],
            {"target": None, "reason": "No target column identified"},
        )

    series = df[target].dropna()

    # No usable values (target entirely missing) — not applicable.
    if len(series) == 0:
        return _result(
            "Class Imbalance", 100, 0.05, [], [],
            {"target": target, "reason": "Target column is entirely missing"},
        )

    n_unique = series.nunique()

    # Skip if continuous target (likely regression)
    if n_unique > 20 or (n_unique / len(series)) > 0.5:
        return _result(
            "Class Imbalance", 100, 0.05, [], [],
            {"target": target, "task": "regression", "reason": "Continuous target"},
        )

    counts = series.value_counts()
    majority = int(counts.iloc[0])
    minority = int(counts.iloc[-1])
    ratio = round(minority / majority, 3) if majority > 0 else 0
    class_dist = {str(k): int(v) for k, v in counts.items()}

    issues = []
    suggestions = []
    details = {
        "target": target,
        "task": "classification",
        "n_classes": n_unique,
        "class_distribution": class_dist,
        "imbalance_ratio": ratio,
    }

    if ratio < 0.1:
        issues.append(
            f"SEVERE imbalance: minority class is only {ratio*100:.1f}% of majority"
        )
        suggestions.append("USE SMOTE, oversampling, or class_weight='balanced'")
        suggestions.append("CONSIDER collecting more minority class samples")
    elif ratio < 0.3:
        issues.append(
            f"Moderate imbalance: minority/majority ratio = {ratio}"
        )
        suggestions.append(
            "TRY class_weight='balanced' or stratified sampling"
        )
    elif ratio < 0.5:
        issues.append(f"Slight imbalance: minority/majority ratio = {ratio}")

    score = min(100, ratio * 100 + 50) if ratio < 0.5 else 100
    return _result("Class Imbalance", score, 0.15, issues, suggestions, details)


# ---------------------------------------------------------------------------
# 5. Correlation / Multicollinearity Check
# ---------------------------------------------------------------------------

def check_correlation(
    df: pd.DataFrame, target: Optional[str] = None
) -> dict[str, Any]:
    """Detect highly correlated feature pairs (multicollinearity).

    Note: correlations between features and the *target* column are
    excluded — a feature that predicts the target well is desirable.
    """
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()

    # Exclude target from multicollinearity check
    if target and target in numeric_cols:
        numeric_cols = [c for c in numeric_cols if c != target]

    if len(numeric_cols) < 2:
        return _result(
            "Multicollinearity", 100, 0.10, [], [],
            {"numeric_columns": len(numeric_cols)},
        )

    corr_matrix = df[numeric_cols].corr().abs()
    high_corr_pairs = []

    for i in range(len(numeric_cols)):
        for j in range(i + 1, len(numeric_cols)):
            corr_val = corr_matrix.iloc[i, j]
            if not math.isnan(corr_val) and corr_val > 0.85:
                high_corr_pairs.append({
                    "col_a": numeric_cols[i],
                    "col_b": numeric_cols[j],
                    "correlation": round(float(corr_val), 3),
                })

    issues = []
    suggestions = []
    details = {
        "high_corr_pairs": high_corr_pairs,
        "n_high_corr": len(high_corr_pairs),
    }

    for pair in high_corr_pairs:
        corr = pair["correlation"]
        col_a, col_b = pair["col_a"], pair["col_b"]

        if corr > 0.95:
            issues.append(
                f"'{col_a}' & '{col_b}' have {corr} correlation — near identical"
            )
            suggestions.append(f"DROP one of '{col_a}' or '{col_b}'")
        elif corr > 0.85:
            issues.append(
                f"'{col_a}' & '{col_b}' have {corr} correlation — high"
            )
            suggestions.append(
                f"CONSIDER dropping one of '{col_a}' or '{col_b}', "
                f"or use PCA/VIF analysis"
            )

    penalty = len(high_corr_pairs) * 8
    score = max(0, 100 - penalty)
    return _result(
        "Multicollinearity", score, 0.10, issues, suggestions, details
    )


# ---------------------------------------------------------------------------
# 6. Data Types Check
# ---------------------------------------------------------------------------

def check_types(df: pd.DataFrame) -> dict[str, Any]:
    """Detect columns with wrong or mixed data types."""
    issues = []
    suggestions = []
    details = {"columns": {}}
    penalty = 0

    for col in df.columns:
        col_info = {"dtype": str(df[col].dtype)}
        non_null = df[col].dropna()

        if len(non_null) == 0:
            continue

        # Check if object/string column has numbers hiding as strings
        if df[col].dtype == object or str(df[col].dtype) in ("string", "str"):
            numeric_count = 0
            for val in non_null.head(100):
                try:
                    float(str(val))
                    numeric_count += 1
                except (ValueError, TypeError):
                    pass

            pct_numeric = numeric_count / min(len(non_null), 100) * 100

            if pct_numeric > 80:
                col_info["issue"] = "numeric_as_string"
                issues.append(
                    f"'{col}' looks numeric but stored as text ({pct_numeric:.0f}%)"
                )
                suggestions.append(
                    f"CONVERT '{col}' with pd.to_numeric(df['{col}'], errors='coerce')"
                )
                penalty += 8

            elif pct_numeric > 30:
                col_info["issue"] = "mixed_types"
                issues.append(f"'{col}' has mixed types (numbers + text)")
                suggestions.append(f"CLEAN '{col}' — split or convert to one type")
                penalty += 12

        # Check for date-like strings
        if df[col].dtype == object or str(df[col].dtype) in ("string", "str"):
            sample = non_null.head(20).astype(str)
            date_patterns = [
                r"\d{4}-\d{2}-\d{2}",
                r"\d{2}/\d{2}/\d{4}",
                r"\d{2}-\d{2}-\d{4}",
            ]
            for pattern in date_patterns:
                matches = sum(1 for v in sample if re.match(pattern, v))
                if matches > len(sample) * 0.7:
                    col_info["issue"] = "date_as_string"
                    issues.append(f"'{col}' looks like dates stored as text")
                    suggestions.append(
                        f"CONVERT '{col}' with pd.to_datetime(df['{col}'])"
                    )
                    penalty += 5
                    break

        details["columns"][col] = col_info

    score = max(0, 100 - penalty)
    return _result("Data Types", score, 0.10, issues, suggestions, details)


# ---------------------------------------------------------------------------
# 7. Constant / Near-Constant Features Check
# ---------------------------------------------------------------------------

def check_constants(df: pd.DataFrame) -> dict[str, Any]:
    """Detect constant or near-constant columns (zero variance)."""
    issues = []
    suggestions = []
    details = {"columns": {}}
    penalty = 0

    for col in df.columns:
        non_null = df[col].dropna()
        if len(non_null) == 0:
            continue

        n_unique = non_null.nunique()
        top_freq = non_null.value_counts().iloc[0] / len(non_null) * 100

        if n_unique == 1:
            details["columns"][col] = {"type": "constant", "unique": 1}
            issues.append(f"'{col}' is constant (only 1 value) — zero information")
            suggestions.append(f"DROP '{col}' — adds no value to the model")
            penalty += 10
        elif top_freq > 97:
            details["columns"][col] = {
                "type": "near_constant",
                "dominant_pct": round(top_freq, 1),
            }
            issues.append(
                f"'{col}' is near-constant ({top_freq:.1f}% same value)"
            )
            suggestions.append(f"CONSIDER dropping '{col}' — very low variance")
            penalty += 5

    score = max(0, 100 - penalty)
    return _result(
        "Constant Features", score, 0.05, issues, suggestions, details
    )


# ---------------------------------------------------------------------------
# 8. High Cardinality Check
# ---------------------------------------------------------------------------

def check_cardinality(df: pd.DataFrame) -> dict[str, Any]:
    """Detect categorical columns with too many unique values."""
    cat_cols = df.select_dtypes(
        include=["object", "category", "string"]
    ).columns.tolist()

    if not cat_cols:
        return _result(
            "High Cardinality", 100, 0.05, [], [],
            {"categorical_columns": 0},
        )

    issues = []
    suggestions = []
    details = {"columns": {}}
    penalty = 0

    for col in cat_cols:
        n_unique = df[col].nunique()
        n_rows = len(df)
        uniqueness_ratio = n_unique / n_rows if n_rows > 0 else 0

        details["columns"][col] = {
            "unique_values": n_unique,
            "uniqueness_ratio": round(uniqueness_ratio, 3),
        }

        if uniqueness_ratio > 0.9:
            issues.append(
                f"'{col}' has {n_unique} unique values — likely an ID column"
            )
            suggestions.append(
                f"DROP '{col}' — appears to be an identifier, not a feature"
            )
            penalty += 10
        elif uniqueness_ratio > 0.5 or n_unique > 100:
            issues.append(
                f"'{col}' has {n_unique} unique values — high cardinality"
            )
            suggestions.append(
                f"REDUCE '{col}' cardinality with grouping, "
                f"target encoding, or hashing"
            )
            penalty += 5

    score = max(0, 100 - penalty)
    return _result(
        "High Cardinality", score, 0.05, issues, suggestions, details
    )


# ---------------------------------------------------------------------------
# 9. Dataset Size Check
# ---------------------------------------------------------------------------

def check_size(df: pd.DataFrame) -> dict[str, Any]:
    """Check if dataset has enough rows and columns for ML."""
    n_rows, n_cols = df.shape
    issues = []
    suggestions = []
    details = {"rows": n_rows, "columns": n_cols, "cells": n_rows * n_cols}

    if n_rows < 30:
        issues.append(f"Only {n_rows} rows — too small for most ML models")
        suggestions.append("COLLECT more data — aim for at least 100+ rows")
        score = 20
    elif n_rows < 100:
        issues.append(f"Only {n_rows} rows — marginal for ML")
        suggestions.append("CONSIDER collecting more data for better accuracy")
        score = 55
    elif n_rows < 500:
        issues.append(f"{n_rows} rows — okay for simple models")
        score = 75
    else:
        score = 100

    if n_cols < 2:
        issues.append(f"Only {n_cols} column — need features + target")
        suggestions.append("ADD more feature columns")
        score = min(score, 30)
    elif n_cols > 200:
        issues.append(f"{n_cols} columns — very high dimensional")
        suggestions.append(
            "APPLY dimensionality reduction (PCA, feature selection)"
        )
        score = min(score, 70)

    # Check if more columns than rows (curse of dimensionality)
    if n_cols > n_rows and n_rows > 0:
        issues.append(
            f"More columns ({n_cols}) than rows ({n_rows}) — "
            f"curse of dimensionality"
        )
        suggestions.append("REDUCE features or collect more rows")
        score = min(score, 40)

    return _result("Dataset Size", score, 0.10, issues, suggestions, details)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _result(
    name: str,
    score: float,
    weight: float,
    issues: list[str],
    suggestions: list[str],
    details: dict,
) -> dict[str, Any]:
    """Create a standardized result dict."""
    return {
        "name": name,
        "score": round(max(0, min(100, score)), 1),
        "weight": weight,
        "issues": issues,
        "suggestions": suggestions,
        "details": details,
    }


def _guess_target(df: pd.DataFrame) -> Optional[str]:
    """Try to guess which column is the target variable.

    Heuristics:
        - Last column (most common convention)
        - Column named 'target', 'label', 'class', 'y', 'output'
    """
    target_names = {"target", "label", "class", "y", "output", "survived",
                    "diagnosis", "result", "outcome", "category", "status"}

    for col in df.columns:
        if col.lower().strip() in target_names:
            return col

    # Default: last column
    return df.columns[-1] if len(df.columns) > 0 else None
