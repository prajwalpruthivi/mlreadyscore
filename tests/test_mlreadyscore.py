"""Tests for mlreadyscore."""

import numpy as np
import pandas as pd
import pytest

from mlreadyscore import ReadinessReport, check
from mlreadyscore.checks import (
    check_cardinality,
    check_constants,
    check_correlation,
    check_duplicates,
    check_imbalance,
    check_missing,
    check_outliers,
    check_types,
)

# ---------------------------------------------------------------------------
# Test Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def clean_df():
    """A clean dataset with no issues."""
    np.random.seed(42)
    return pd.DataFrame({
        "age": np.random.randint(18, 80, 200),
        "income": np.random.normal(50000, 15000, 200),
        "score": np.random.uniform(0, 100, 200),
        "city": np.random.choice(["Delhi", "Mumbai", "Pune", "Chennai"], 200),
        "target": np.random.choice([0, 1], 200, p=[0.55, 0.45]),
    })


@pytest.fixture
def messy_df():
    """A messy dataset full of problems."""
    np.random.seed(42)
    n = 100
    df = pd.DataFrame({
        "id": range(n),
        "age": [25] * 98 + [None, None],  # near-constant + missing
        "price": list(range(95)) + [999999, 888888, 777777, None, None],  # outliers
        "name": [f"user_{i}" for i in range(n)],  # high cardinality
        "date_col": ["2024-01-15"] * n,  # date as string
        "num_as_str": [str(i) for i in range(n)],  # numeric as string
        "const_col": ["same"] * n,  # constant
        "target": [0] * 95 + [1] * 5,  # heavy imbalance
    })
    # Add duplicate rows
    df = pd.concat([df, df.head(10)], ignore_index=True)
    return df


# ---------------------------------------------------------------------------
# Test: check() main function
# ---------------------------------------------------------------------------

class TestCheckFunction:

    def test_check_with_dataframe(self, clean_df):
        report = check(clean_df)
        assert isinstance(report, ReadinessReport)
        assert 0 <= report.score <= 100
        assert report.grade in [
            "A+", "A", "A-", "B+", "B", "B-",
            "C+", "C", "C-", "D+", "D", "D-", "F",
        ]

    def test_check_with_csv(self, clean_df, tmp_path):
        csv_path = tmp_path / "test.csv"
        clean_df.to_csv(csv_path, index=False)
        report = check(str(csv_path))
        assert isinstance(report, ReadinessReport)
        assert report.score > 0

    def test_check_with_target(self, clean_df):
        report = check(clean_df, target="target")
        assert report.dataset_info["target"] == "target"

    def test_check_file_not_found(self):
        with pytest.raises(FileNotFoundError):
            check("nonexistent.csv")

    def test_check_empty_df(self):
        with pytest.raises(ValueError, match="empty"):
            check(pd.DataFrame())

    def test_check_invalid_input(self):
        with pytest.raises(TypeError):
            check(12345)

    def test_check_warns_on_unknown_target(self):
        df = pd.DataFrame({"a": [1, 2, 3, 4, 5], "b": [5, 4, 3, 2, 1]})
        with pytest.warns(UserWarning, match="not found in columns"):
            check(df, target="does_not_exist")

    def test_clean_scores_higher_than_messy(self, clean_df, messy_df):
        clean_report = check(clean_df)
        messy_report = check(messy_df)
        assert clean_report.score > messy_report.score


# ---------------------------------------------------------------------------
# Test: ReadinessReport
# ---------------------------------------------------------------------------

class TestReadinessReport:

    def test_to_dict(self, clean_df):
        report = check(clean_df)
        d = report.to_dict()
        assert "score" in d
        assert "grade" in d
        assert "issues" in d
        assert "suggestions" in d
        assert "checks" in d

    def test_to_json(self, clean_df):
        report = check(clean_df)
        j = report.to_json()
        assert isinstance(j, str)
        assert '"score"' in j

    def test_save(self, clean_df, tmp_path):
        report = check(clean_df)
        path = tmp_path / "report.json"
        report.save(path)
        assert path.exists()

    def test_str_output(self, clean_df):
        report = check(clean_df)
        output = str(report)
        assert "ML READINESS REPORT" in output
        assert "Score:" in output

    def test_repr(self, clean_df):
        report = check(clean_df)
        r = repr(report)
        assert "ReadinessReport" in r


# ---------------------------------------------------------------------------
# Test: Individual Checks
# ---------------------------------------------------------------------------

class TestMissingCheck:

    def test_no_missing(self):
        df = pd.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6]})
        result = check_missing(df)
        assert result["score"] == 100
        assert len(result["issues"]) == 0

    def test_heavy_missing(self):
        df = pd.DataFrame({"a": [1, None, None, None, None]})
        result = check_missing(df)
        assert result["score"] < 50
        assert len(result["issues"]) > 0


class TestDuplicateCheck:

    def test_no_duplicates(self):
        df = pd.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6]})
        result = check_duplicates(df)
        assert result["score"] == 100

    def test_with_duplicates(self):
        df = pd.DataFrame({"a": [1, 1, 2], "b": [3, 3, 4]})
        result = check_duplicates(df)
        assert result["score"] < 100
        assert result["details"]["duplicate_rows"] == 1


class TestOutlierCheck:

    def test_no_outliers(self):
        df = pd.DataFrame({"a": list(range(100))})
        result = check_outliers(df)
        assert result["score"] >= 90

    def test_with_outliers(self):
        data = list(range(100)) + [99999]
        df = pd.DataFrame({"a": data})
        result = check_outliers(df)
        assert result["details"]["columns"]["a"]["outlier_count"] > 0


class TestImbalanceCheck:

    def test_balanced(self):
        df = pd.DataFrame({"target": [0, 1, 0, 1, 0, 1]})
        result = check_imbalance(df, target="target")
        assert result["score"] == 100

    def test_imbalanced(self):
        df = pd.DataFrame({"target": [0] * 95 + [1] * 5})
        result = check_imbalance(df, target="target")
        assert result["score"] < 60
        assert len(result["suggestions"]) > 0

    def test_all_missing_target_does_not_crash(self):
        # Regression: an entirely-NaN target used to raise ZeroDivisionError.
        df = pd.DataFrame({"f": [1, 2, 3], "target": [None, None, None]})
        result = check_imbalance(df, target="target")
        assert result["score"] == 100
        assert result["weight"] == 0.05

    def test_not_applicable_weight_is_consistent(self):
        # No-target and continuous-target both down-weight identically.
        no_target = check_imbalance(pd.DataFrame({"a": [1, 2], "b": [3, 4]}))
        continuous = check_imbalance(
            pd.DataFrame({"y": list(range(100))}), target="y"
        )
        assert no_target["weight"] == continuous["weight"] == 0.05


class TestCorrelationCheck:

    def test_no_high_correlation(self):
        np.random.seed(42)
        df = pd.DataFrame({
            "a": np.random.randn(100),
            "b": np.random.randn(100),
        })
        result = check_correlation(df)
        assert result["score"] >= 90

    def test_perfect_correlation(self):
        df = pd.DataFrame({"a": range(100), "b": range(100)})
        result = check_correlation(df)
        assert result["score"] < 100
        assert len(result["issues"]) > 0


class TestTypesCheck:

    def test_clean_types(self):
        df = pd.DataFrame({"a": [1, 2, 3], "b": ["x", "y", "z"]})
        result = check_types(df)
        assert result["score"] >= 90

    def test_numeric_as_string(self):
        df = pd.DataFrame({"a": ["1", "2", "3", "4", "5"]})
        result = check_types(df)
        assert result["score"] < 100
        assert any("numeric" in s.lower() for s in result["issues"])


class TestConstantCheck:

    def test_no_constants(self):
        df = pd.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6]})
        result = check_constants(df)
        assert result["score"] == 100

    def test_constant_column(self):
        df = pd.DataFrame({"a": [1, 1, 1], "b": [4, 5, 6]})
        result = check_constants(df)
        assert result["score"] < 100
        assert len(result["suggestions"]) > 0


class TestCardinalityCheck:

    def test_low_cardinality(self):
        df = pd.DataFrame({"a": ["x", "y", "z"] * 20})
        result = check_cardinality(df)
        assert result["score"] == 100

    def test_high_cardinality(self):
        df = pd.DataFrame({"a": [f"id_{i}" for i in range(100)]})
        result = check_cardinality(df)
        assert result["score"] < 100
