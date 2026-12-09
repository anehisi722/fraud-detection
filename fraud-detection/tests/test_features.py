import warnings

import pandas as pd
import pytest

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
    with pytest.warns(UserWarning, match=r"1 transaction\(s\) have no matching account.*\[2\]"):
        build_model_frame(_transactions([1001, 9999]), _accounts())


def test_all_accounts_matched_gives_no_warning():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        build_model_frame(_transactions([1001, 1001]), _accounts())
