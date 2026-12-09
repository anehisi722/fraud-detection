"""The review queue is saved as a CSV after every run."""

from pathlib import Path

import pandas as pd
import pytest

from analyze_fraud import REVIEW_QUEUE_FILE, main, save_review_queue
from data_checks import DataQualityWarning

SAMPLE_DATA_DIR = Path(__file__).resolve().parent / "fixtures" / "sample_data"
COLUMNS = ["review_type", "transaction_id", "details", "decision", "notes"]


def _messy_data(folder):
    """Sample data with one blank risk field and one possible duplicate chargeback."""
    folder.mkdir()
    pd.read_csv(SAMPLE_DATA_DIR / "accounts.csv").to_csv(folder / "accounts.csv", index=False)

    transactions = pd.read_csv(SAMPLE_DATA_DIR / "transactions.csv").astype({"device_risk_score": "object"})
    transactions.loc[transactions["transaction_id"] == 50010, "device_risk_score"] = None
    transactions.to_csv(folder / "transactions.csv", index=False)

    chargebacks = pd.read_csv(SAMPLE_DATA_DIR / "chargebacks.csv")
    extra = pd.DataFrame([{
        "transaction_id": 50013, "chargeback_date": "2026-03-22",
        "chargeback_reason": "card_not_present", "loss_amount_usd": 150,
    }])
    pd.concat([chargebacks, extra]).to_csv(folder / "chargebacks.csv", index=False)
    return folder


def _read(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def test_run_saves_every_review_item(tmp_path):
    output = tmp_path / "output"
    with pytest.warns(DataQualityWarning):
        main(_messy_data(tmp_path / "data"), output)

    saved = _read(output / REVIEW_QUEUE_FILE)
    assert list(saved.columns) == COLUMNS
    assert sorted(zip(saved["review_type"], saved["transaction_id"])) == [
        ("blank risk fields", "50010"),
        ("possible duplicate chargeback", "50013"),
    ]


def test_saved_details_survive_commas_and_dollar_signs(tmp_path):
    # Details contain commas and "$150.00"; the CSV must keep them intact.
    output = tmp_path / "output"
    with pytest.warns(DataQualityWarning):
        main(_messy_data(tmp_path / "data"), output)

    saved = _read(output / REVIEW_QUEUE_FILE).set_index("transaction_id")
    assert saved.loc["50013", "details"] == (
        "2 chargebacks of $150.00 with no chargeback ID to tell them apart "
        "(reasons: card_not_present, fraud_claim). Counted once; confirm whether they are separate."
    )
    assert saved.loc["50010", "details"] == (
        "Blank: device_risk_score. Labelled low, but could be medium if filled in."
    )


def test_clean_run_saves_headers_only(tmp_path):
    main(SAMPLE_DATA_DIR, tmp_path)
    saved = _read(tmp_path / REVIEW_QUEUE_FILE)
    assert list(saved.columns) == COLUMNS
    assert saved.empty


def test_each_run_replaces_the_previous_file(tmp_path):
    output = tmp_path / "output"
    with pytest.warns(DataQualityWarning):
        main(_messy_data(tmp_path / "data"), output)
    assert len(_read(output / REVIEW_QUEUE_FILE)) == 2

    main(SAMPLE_DATA_DIR, output)  # clean data: the old items must not linger
    assert _read(output / REVIEW_QUEUE_FILE).empty


def test_output_folder_is_created_if_missing(tmp_path):
    output = tmp_path / "does" / "not" / "exist"
    path = save_review_queue(pd.DataFrame(columns=COLUMNS[:3]), output)
    assert path == output / REVIEW_QUEUE_FILE
    assert path.exists()


def test_report_says_where_the_file_was_saved(tmp_path, capsys):
    main(SAMPLE_DATA_DIR, tmp_path)
    output = capsys.readouterr().out
    assert f"Review queue saved to {tmp_path / REVIEW_QUEUE_FILE} (0 item(s))" in output


# --- Decision and notes columns for reviewers -------------------------------

def _queue(*items):
    return pd.DataFrame(
        [{"review_type": t, "transaction_id": i, "details": d} for t, i, d in items],
        columns=COLUMNS[:3],
    )


BLANK = ("blank risk fields", "50010", "Blank: device_risk_score. Labelled low, but could be medium if filled in.")
DUP = ("possible duplicate chargeback", "50013", "2 chargebacks of $150.00 ... confirm whether they are separate.")
NEW = ("blank risk fields", "50001", "Blank: velocity_24h. Labelled low, but could be medium if filled in.")


def _review(path, transaction_id, decision, notes):
    """Simulate a reviewer typing into the saved spreadsheet."""
    saved = _read(path)
    row = saved["transaction_id"] == transaction_id
    saved.loc[row, "decision"] = decision
    saved.loc[row, "notes"] = notes
    saved.to_csv(path, index=False)


def test_new_items_have_empty_decision_and_notes(tmp_path):
    saved = _read(save_review_queue(_queue(BLANK, DUP), tmp_path))
    assert list(saved.columns) == COLUMNS
    assert (saved["decision"] == "").all()
    assert (saved["notes"] == "").all()


def test_reviewer_entries_survive_the_next_run(tmp_path):
    path = save_review_queue(_queue(BLANK, DUP), tmp_path)
    _review(path, "50013", "separate", "Two real disputes, confirmed with bank, ref 12345")

    saved = _read(save_review_queue(_queue(BLANK, DUP), tmp_path)).set_index("transaction_id")
    assert saved.loc["50013", "decision"] == "separate"
    assert saved.loc["50013", "notes"] == "Two real disputes, confirmed with bank, ref 12345"
    assert saved.loc["50010", "decision"] == ""


def test_new_items_are_added_alongside_reviewed_ones(tmp_path):
    path = save_review_queue(_queue(BLANK), tmp_path)
    _review(path, "50010", "data fixed", "")

    saved = _read(save_review_queue(_queue(BLANK, NEW), tmp_path)).set_index("transaction_id")
    assert saved.loc["50010", "decision"] == "data fixed"
    assert saved.loc["50001", "decision"] == ""


def test_items_no_longer_flagged_drop_off(tmp_path):
    path = save_review_queue(_queue(BLANK, DUP), tmp_path)
    _review(path, "50010", "data fixed", "Device score added")

    saved = _read(save_review_queue(_queue(DUP), tmp_path))
    assert list(saved["transaction_id"]) == ["50013"]


def test_changed_details_need_a_fresh_review(tmp_path):
    path = save_review_queue(_queue(BLANK), tmp_path)
    _review(path, "50010", "not an issue", "")

    changed = (BLANK[0], BLANK[1], "Blank: device_risk_score, is_international. Labelled low, but could be high if filled in.")
    saved = _read(save_review_queue(_queue(changed), tmp_path))
    assert saved.loc[0, "decision"] == ""


def test_old_file_without_reviewer_columns_is_upgraded(tmp_path):
    # A file saved before these columns existed.
    _queue(BLANK).to_csv(tmp_path / REVIEW_QUEUE_FILE, index=False)
    saved = _read(save_review_queue(_queue(BLANK), tmp_path))
    assert list(saved.columns) == COLUMNS
    assert saved.loc[0, "decision"] == ""


def test_notes_only_entry_is_kept(tmp_path):
    path = save_review_queue(_queue(BLANK), tmp_path)
    _review(path, "50010", "", "Waiting on device data from vendor")
    saved = _read(save_review_queue(_queue(BLANK), tmp_path))
    assert saved.loc[0, "notes"] == "Waiting on device data from vendor"


def test_reviewer_entries_survive_a_full_report_run(tmp_path):
    data, output = _messy_data(tmp_path / "data"), tmp_path / "output"
    with pytest.warns(DataQualityWarning):
        main(data, output)
    _review(output / REVIEW_QUEUE_FILE, "50013", "duplicate", "Same dispute, sent twice")

    with pytest.warns(DataQualityWarning):
        main(data, output)
    saved = _read(output / REVIEW_QUEUE_FILE).set_index("transaction_id")
    assert saved.loc["50013", "decision"] == "duplicate"
    assert saved.loc["50013", "notes"] == "Same dispute, sent twice"
    assert len(saved) == 2
