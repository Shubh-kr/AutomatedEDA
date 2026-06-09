"""Core EDA pipeline: data loading, preprocessing, and profiling."""

import os
import numpy as np
import pandas as pd


DATA_URL = "https://raw.githubusercontent.com/Tecnogramme/dataset/master/car_ad.csv"
LOCAL_PATH = "car_ad.csv"


def load_data(path_or_url: str = None, encoding: str = "latin-1") -> pd.DataFrame:
    """Load dataset from local file if it exists, otherwise from URL."""
    source = path_or_url or (LOCAL_PATH if os.path.exists(LOCAL_PATH) else DATA_URL)
    return pd.read_csv(source, encoding=encoding)


def hierarchical_impute_numeric(df: pd.DataFrame, col: str) -> pd.Series:
    """Fill NaN in `col` with median at (car, model), then (car), then global."""
    group_med = df.groupby(["car", "model"])[col].transform("median")
    brand_med = df.groupby("car")[col].transform("median")
    global_med = df[col].median()
    return df[col].fillna(group_med).fillna(brand_med).fillna(global_med)


def hierarchical_impute_categorical(df: pd.DataFrame, col: str) -> pd.Series:
    """Fill NaN in `col` with mode at (car, model), then (car), then global."""
    def _mode(s):
        m = s.mode()
        return m.iloc[0] if not m.empty else np.nan

    group_mode = df.groupby(["car", "model"])[col].transform(_mode)
    brand_mode = df.groupby("car")[col].transform(_mode)
    global_mode = df[col].mode().iloc[0]
    return df[col].fillna(group_mode).fillna(brand_mode).fillna(global_mode)


def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    """Full preprocessing pipeline: clean, deduplicate, impute."""
    df = df.copy()

    # Treat 'Other' engType and zero price/mileage as missing
    df.replace({"engType": "Other", "price": 0, "mileage": 0}, np.nan, inplace=True)

    df.drop_duplicates(inplace=True)
    df.reset_index(drop=True, inplace=True)

    for col in ["price", "engV", "mileage"]:
        df[col] = hierarchical_impute_numeric(df, col)
    for col in ["drive", "engType"]:
        df[col] = hierarchical_impute_categorical(df, col)

    return df


def generate_profile_report(df: pd.DataFrame, output_path: str) -> None:
    """Generate a ydata-profiling HTML report."""
    from ydata_profiling import ProfileReport
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    ProfileReport(df).to_file(output_file=output_path)


if __name__ == "__main__":
    df = load_data()
    print(f"Loaded: {df.shape}")
    df = preprocess(df)
    print(f"After preprocessing: {df.shape}, nulls: {df.isnull().sum().sum()}")
