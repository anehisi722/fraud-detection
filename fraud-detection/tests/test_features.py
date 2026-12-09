import warnings

import pandas as pd
import pytest

from data_checks import DataQualityWarning
from features import build_model_frame


def _transactions(account_ids):
    return pd.DataFrame(
        {
            "transaction_id": list(range(1, len(account_ids) + 1)),
            "account_id": account_ids,
            "amount_usd": [100.0] * len(account_ids),
            "failed_logins_24h": [0] * len(account_ids),
        }
    )


def _accounts():
    return pd.DataFrame({"account_id": [1001], "prior_chargebacks": [2]})


def test_missing_account_triggers_warning():
    with pytest.warns(DataQualityWarning, match=r"1 transaction\(s\) have no matching account.*\[2\]"):
        build_model_frame(_transactions([1001, 9999]), _accounts())


def test_all_accounts_matched_gives_no_warning():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        build_model_frame(_transactions([1001, 1001]), _accounts())


def test_merge_keeps_one_row_per_transaction_and_attaches_account_history():
    frame = build_model_frame(_transactions([1001, 1001, 1001]), _accounts())
    assert len(frame) == 3
    assert list(frame["prior_chargebacks"]) == [2, 2, 2]


def test_account_ids_match_across_number_and_text_types():
    accounts = _accounts().astype({"account_id": str})
    frame = build_model_frame(_transactions([1001]), accounts)
    assert frame.loc[0, "prior_chargebacks"] == 2
