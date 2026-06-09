import numpy as np
import pandas as pd
import pytest

from eda_pipeline import (
    hierarchical_impute_categorical,
    hierarchical_impute_numeric,
    preprocess,
)


@pytest.fixture
def sample_df():
    return pd.DataFrame(
        {
            "car": ["Toyota", "Toyota", "BMW", "BMW"],
            "model": ["Camry", "Camry", "X5", "X5"],
            "price": [10000.0, np.nan, 50000.0, np.nan],
            "mileage": [100.0, 200.0, np.nan, 150.0],
            "engV": [2.0, np.nan, 3.0, np.nan],
            "drive": ["front", np.nan, "full", np.nan],
            "engType": ["Petrol", np.nan, "Diesel", np.nan],
            "body": ["sedan", "sedan", "crossover", "crossover"],
            "registration": ["yes", "yes", "yes", "yes"],
            "year": [2010, 2011, 2015, 2016],
        }
    )


def test_numeric_imputation_fills_nulls(sample_df):
    result = hierarchical_impute_numeric(sample_df, "price")
    assert result.isnull().sum() == 0


def test_numeric_imputation_uses_group_median(sample_df):
    result = hierarchical_impute_numeric(sample_df, "price")
    # Toyota Camry group median is 10000; the NaN row should get 10000
    assert result.iloc[1] == 10000.0


def test_categorical_imputation_fills_nulls(sample_df):
    result = hierarchical_impute_categorical(sample_df, "drive")
    assert result.isnull().sum() == 0


def test_categorical_imputation_uses_group_mode(sample_df):
    result = hierarchical_impute_categorical(sample_df, "drive")
    assert result.iloc[1] == "front"


def test_preprocess_removes_duplicates():
    df = pd.DataFrame(
        {
            "car": ["A", "A"],
            "model": ["m", "m"],
            "price": [1.0, 1.0],
            "mileage": [10.0, 10.0],
            "engV": [1.0, 1.0],
            "drive": ["f", "f"],
            "engType": ["G", "G"],
            "body": ["s", "s"],
            "registration": ["yes", "yes"],
            "year": [2010, 2010],
        }
    )
    result = preprocess(df)
    assert len(result) == 1


def test_preprocess_zero_price_treated_as_nan(sample_df):
    sample_df.loc[0, "price"] = 0
    result = preprocess(sample_df)
    assert result["price"].isnull().sum() == 0


def test_preprocess_other_engtype_treated_as_nan(sample_df):
    sample_df.loc[0, "engType"] = "Other"
    result = preprocess(sample_df)
    assert (result["engType"] == "Other").sum() == 0


def test_preprocess_no_nulls_remaining(sample_df):
    result = preprocess(sample_df)
    assert result.isnull().sum().sum() == 0
