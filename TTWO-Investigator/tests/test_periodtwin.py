import torch
import torch.nn as nn

from ttwo.train.periodtwin_data import mask, meta_prefix, parse_period, period_span, perturb_value
from ttwo.train.periodtwin_train import LoRALinear


def test_parse_period_fiscal_calendar():
    assert parse_period("Q2 FY2027") == (2, 2027)
    assert parse_period("Three Months Ended September 30, 2026") == (2, 2027)   # FY ends March 31
    assert parse_period("three months ended March 31, 2025") == (4, 2025)
    assert parse_period("Fiscal Year Ending March 31, 2025") == (None, 2025)
    assert parse_period("FY25") == (None, 2025)
    assert parse_period("the second quarter of fiscal 2027") == (2, 2027)
    assert parse_period("Six Months Ended September 30, 2025") is None
    assert parse_period(None) is None


def test_period_span_and_prefix():
    assert period_span(2, 2027) == "Jul-Sep 2026"
    assert period_span(4, 2025) == "Jan-Mar 2025"
    assert period_span(None, 2026) == "Apr 2025-Mar 2026"
    c = {"doc_type": "10-K", "reported_period": "Q4 FY2025", "published": "2025-05-20"}
    assert meta_prefix(c) == "Take-Two Interactive | 10-K | FY2025 (Apr 2024-Mar 2025) | published 2025-05-20\n"


def test_mask_removes_numbers_and_dates():
    a = mask("Net Bookings of $1.60 billion in the second quarter of fiscal 2027")
    b = mask("Net Bookings of $1.96 billion in the third quarter of fiscal 2026")
    assert a.split() == b.split()


def test_perturb_value_changes_scale():
    import random
    t = "Net Bookings were $1.6 billion."
    assert perturb_value(t, "$1.6 billion", random.Random(0)) == "Net Bookings were $1.6 million."
    assert perturb_value(t, "$9 billion", random.Random(0)) is None


def test_lora_starts_at_base_and_merges_exactly():
    torch.manual_seed(0)
    base = nn.Linear(8, 6)
    lora = LoRALinear(base, r=2, alpha=4, dropout=0.0)
    x = torch.randn(3, 8)
    assert torch.allclose(lora(x), base(x))              # B = 0 -> identical to the pretrained layer
    with torch.no_grad():
        lora.B.normal_()
    merged = lora.merged()
    assert torch.allclose(merged(x), lora(x), atol=1e-5)  # merge is lossless
