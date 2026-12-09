"""Check and clean the input files before they are scored.

Real-world files arrive with inconsistent formats ("$1,250.00", "Y"/"N",
"GIFT_CARDS"), blanks and duplicates. Problems that would make the results
untrustworthy stop the run with a clear error; problems that can be handled
are fixed and reported with a DataQualityWarning so someone can follow up.
"""

from __future__ import annotations

import warnings

import pandas as pd


class DataQualityWarning(UserWarning):
    """A problem in the input data that was handled but should be reviewed."""


REQUIRED_COLUMNS = {
    "accounts": ["account_id", "kyc_level", "account_age_days", "prior_chargebacks"],
    "transactions": [
        "transaction_id",
        "account_id",
        "amount_usd",
        "merchant_category",
        "device_risk_score",
        "is_international",
        "velocity_24h",
        "failed_logins_24h",
    ],
    "chargebacks": ["transaction_id", "loss_amount_usd"],
}

_YES_NO = {
    "1": 1, "1.0": 1, "y": 1, "yes": 1, "true": 1, "t": 1,
    "0": 0, "0.0": 0, "n": 0, "no": 0, "false": 0, "f": 0,
}


def normalize_id(series: pd.Series) -> pd.Series:
    """Store IDs as trimmed text so 50003, 50003.0 and " 50003" all match."""
    text = series.astype("string").str.strip()
    return text.str.replace(r"\.0$", "", regex=True)


def check_required_columns(df: pd.DataFrame, table: str) -> None:
    missing = [c for c in REQUIRED_COLUMNS[table] if c not in df.columns]
    if missing:
        raise ValueError(f"{table} file is missing required column(s): {missing}")


def _parse_numbers(df: pd.DataFrame, column: str, table: str, id_column: str) -> pd.Series:
    """Convert a column to numbers, accepting "$1,250.00" style text."""
    if pd.api.types.is_numeric_dtype(df[column]):
        return df[column].astype(float)
    text = df[column].astype("string").str.replace(r"[\$,\s]", "", regex=True)
    # Plain floats (blank = NaN), never pandas' nullable <NA>, which the
    # scoring rules cannot compare against numbers.
    numbers = pd.to_numeric(text, errors="coerce").astype(float)
    unreadable = numbers.isna() & text.notna() & (text != "")
    if unreadable.any():
        bad = df.loc[unreadable, [id_column, column]].values.tolist()
        raise ValueError(f"{table}: {column} has values that are not numbers: {bad}")
    return numbers


def _parse_yes_no(df: pd.DataFrame, column: str, table: str, id_column: str) -> pd.Series:
    text = df[column].astype("string").str.strip().str.lower()
    values = text.map(_YES_NO)
    unreadable = values.isna() & text.notna() & (text != "")
    if unreadable.any():
        bad = df.loc[unreadable, [id_column, column]].values.tolist()
        raise ValueError(f"{table}: {column} must be yes/no or 1/0, found: {bad}")
    return values.astype(float)


def _normalize_text(series: pd.Series) -> pd.Series:
    """Lowercase and use underscores, so "Gift Cards" matches "gift_cards"."""
    return (
        series.astype("string")
        .str.strip()
        .str.lower()
        .str.replace(r"[\s\-]+", "_", regex=True)
    )


def _check_ids(df: pd.DataFrame, column: str, table: str) -> None:
    if df[column].isna().any():
        raise ValueError(f"{table}: {df[column].isna().sum()} row(s) have a blank {column}")
    duplicated = df.loc[df[column].duplicated(keep=False), column]
    if not duplicated.empty:
        raise ValueError(
            f"{table}: {column} must be unique, found duplicates: "
            f"{sorted(duplicated.unique().tolist())}"
        )


def _warn_blank(df: pd.DataFrame, columns: list[str], table: str) -> None:
    blanks = {c: int(df[c].isna().sum()) for c in columns if df[c].isna().any()}
    if blanks:
        warnings.warn(
            f"{table}: blank values found {blanks}. Blank risk fields add no "
            f"risk points, so these rows may be under-scored.",
            DataQualityWarning,
        )


def clean_accounts(accounts: pd.DataFrame) -> pd.DataFrame:
    check_required_columns(accounts, "accounts")
    df = accounts.copy()
    df["account_id"] = normalize_id(df["account_id"])
    _check_ids(df, "account_id", "accounts")
    df["kyc_level"] = _normalize_text(df["kyc_level"])
    for column in ["account_age_days", "prior_chargebacks"]:
        df[column] = _parse_numbers(df, column, "accounts", "account_id")
    _warn_blank(df, ["kyc_level", "account_age_days", "prior_chargebacks"], "accounts")
    return df


def clean_transactions(transactions: pd.DataFrame) -> pd.DataFrame:
    check_required_columns(transactions, "transactions")
    df = transactions.copy()
    df["transaction_id"] = normalize_id(df["transaction_id"])
    df["account_id"] = normalize_id(df["account_id"])
    _check_ids(df, "transaction_id", "transactions")
    df["merchant_category"] = _normalize_text(df["merchant_category"])
    df["is_international"] = _parse_yes_no(df, "is_international", "transactions", "transaction_id")
    for column in ["amount_usd", "device_risk_score", "velocity_24h", "failed_logins_24h"]:
        df[column] = _parse_numbers(df, column, "transactions", "transaction_id")
    _warn_blank(
        df,
        ["amount_usd", "merchant_category", "device_risk_score", "is_international",
         "velocity_24h", "failed_logins_24h"],
        "transactions",
    )
    return df


def clean_chargebacks(chargebacks: pd.DataFrame) -> pd.DataFrame:
    check_required_columns(chargebacks, "chargebacks")
    df = chargebacks.copy()
    df["transaction_id"] = normalize_id(df["transaction_id"])
    df["loss_amount_usd"] = _parse_numbers(df, "loss_amount_usd", "chargebacks", "transaction_id")
    # Duplicates and blank losses are handled in summarize_results, which
    # knows each transaction's purchase amount.
    return df
