"""Offline tests for claim splitting, number matching and verification decisions (fake NLI)."""
import numpy as np

from ttwo.ingest import entities as E
from ttwo.verify.verifier import Verifier, all_periods, split_claims


class FakeNLI:
    """Neutral by default; 'contradiction' if the claim says rose and the evidence says decreased."""
    labels = ["contradiction", "entailment", "neutral"]

    def probs(self, premises, hyps):
        out = []
        for p, h in zip(premises, hyps):
            con = 0.95 if ("rose" in h and "decreased" in p) else 0.05
            out.append([con, 0.05, 1 - con - 0.05])
        return np.array(out)


ROWS = [{"entity_id": "metric:net_bookings", "type": "METRIC", "canonical": "Net Bookings", "aliases": "net bookings", "note": ""},
        {"entity_id": "metric:gaap_net_revenue", "type": "METRIC", "canonical": "GAAP net revenue", "aliases": "", "note": ""},
        {"entity_id": "game:gta_vi", "type": "GAME", "canonical": "Grand Theft Auto VI", "aliases": "GTA VI", "note": ""}]
V = Verifier(E.GazetteerMatcher(ROWS), FakeNLI())
EV = [V.evidence_text({"title": "8-K 2026-11-09", "reported_period": "Q2 FY2027", "published": "2026-11-09",
                       "text": "Fiscal second quarter Net Bookings were $1.60 billion. Net Bookings decreased 18% compared to "
                               "$1.96 billion. Outlook for Net Bookings of $8.0 to $8.2 billion. Shares closed at 207.40."})]


def lab(c):
    return V.check_claim(c, EV).label


def test_split_claims_with_citations():
    parts = split_claims("Net Bookings were $1.6 billion [2][3]. They fell 18% [2]. Ok.")
    assert parts == [("Net Bookings were $1.6 billion.", [2, 3]), ("They fell 18%.", [2])]


def test_supported_and_each_error_type():
    assert lab("Net Bookings in the second quarter of fiscal 2027 were $1.6 billion.") == "supported"
    assert lab("Net Bookings in the second quarter of fiscal 2027 were $1.9 billion.") == "unsupported"   # number
    assert lab("Net Bookings in the third quarter of fiscal 2027 were $1.6 billion.") == "unsupported"    # period
    assert lab("GAAP net revenue in the second quarter was $1.6 billion.") == "unsupported"              # metric swap
    assert lab("Grand Theft Auto VI Net Bookings were $1.60 billion.") == "unsupported"                  # entity swap
    assert lab("Net Bookings rose 18% in the quarter.") == "unsupported"                                 # direction (NLI)


def test_range_scale_unitless_numbers_and_prices():
    assert lab("The outlook for Net Bookings is $8 billion to $8.2 billion.") == "supported"
    assert lab("Shares closed at $207.40.") == "supported"
    assert V.check_claim("It took 29 hours to sell out.", EV).missing_numbers                          # bare number


def test_all_periods():
    assert all_periods("fiscal second quarter of FY27 and Q3") == {"Q2", "Q3", "FY2027"}
