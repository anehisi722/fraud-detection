from __future__ import annotations

import warnings

import pandas as pd


def build_model_frame(transactions: pd.DataFrame, accounts: pd.DataFrame) -> pd.DataFrame:
    df = transactions.merge(accounts, on="account_id", how="left")

    # A transaction whose account is missing would silently score as if the
    # customer had no chargeback history. Flag it so it gets investigated.
    unmatched = df.loc[~df["account_id"].isin(accounts["account_id"]), "transaction_id"]
    if not unmatched.empty:
        warnings.warn(
            f"{len(unmatched)} transaction(s) have no matching account and are "
            f"scored without account history: {sorted(unmatched.tolist())}"
        )

    df["is_large_amount"] = (df["amount_usd"] >= 1000).astype(int)
    df["login_pressure"] = pd.cut(
        df["failed_logins_24h"],
        bins=[-1, 0, 2, 100],
        labels=["none", "low", "high"]
    )

    return df
