"""Checks for the RoBERTa detector that need no torch. Run: python -m pytest tests/ -q"""
from src.contract import LABEL_MACHINE
from src.detectors import roberta_ft


def test_imports_without_loading_torch():
    # CI has no torch: the import must not pull it in at module level
    assert roberta_ft.RobertaFT.needs_fit
    assert roberta_ft.RobertaFT.name == "roberta_ft"


def test_input_fits_roberta():
    assert roberta_ft.MAX_TOKENS <= 512


def test_scores_the_machine_column():
    # softmax column 1 is P(machine) only because LABEL_MACHINE is 1
    assert LABEL_MACHINE == 1
