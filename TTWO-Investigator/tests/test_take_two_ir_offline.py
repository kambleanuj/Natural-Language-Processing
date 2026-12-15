"""Offline tests for identifying hand-saved Take-Two IR PDFs by their first-page text.

The first four texts are trimmed copies of the real first pages (Q1 FY2027 files, 2026-12-10).
The Q4 wordings are ASSUMED variants, to be confirmed when real Q4 files arrive.
"""
from pathlib import Path

from ttwo.collect.take_two_ir import find_link, identify, load_links

REMARKS = ("1\n\nSAFE HARBOR – Nicole Shevins\n• Good morning. Thank you for joining our conference call "
           "to discuss our results for the\nfirst quarter of Fiscal Year 2027, ended June 30, 2026.")
DECK = "TAKE-TWO INTERACTIVE\nSOFTWARE, INC.\n(NASDAQ: TTWO)\nFIRST QUARTER FISCAL 2027 RESULTS\n& GUIDANCE SUMMARY"
INVESTOR = "TAKE-TWO INTERACTIVE\nSOFTWARE, INC.\nAUGUST 2026\n(NASDAQ: TTWO)"
RELEASE = ("Exhibit 99.1\nFOR IMMEDIATE RELEASE\nCONTACT:\n(Investor Relations)\n"
           "Take-Two Interactive Software, Inc. Reports Results for Fiscal First Quarter 2027\n"
           "Fiscal first quarter Net Bookings were $1.39 billion")   # real wording (bug found 2026-12-10)


def test_identify_real_first_pages():
    assert identify(REMARKS) == ("Q1 FY2027", "prepared_remarks")
    assert identify(DECK) == ("Q1 FY2027", "earnings_presentation")
    assert identify(INVESTOR) == ("AUGUST 2026", "investor_presentation")
    assert identify(RELEASE) == ("Q1 FY2027", "earnings_release")
    assert identify("Some unrelated PDF about cats") is None
    # Q3 FY26 script has no "SAFE HARBOR" heading (real text, 2026-12-10)
    assert identify("1\n\nQ3 Fiscal Year 2026 Conference Call\n• Good afternoon. Thank you for joining our "
                    "conference call to discuss our results for the\nthird quarter of Fiscal Year 2026, "
                    "ended December 31, 2025.") == ("Q3 FY2026", "prepared_remarks")
    # Q4 FY25 deck page 1 is an image; this is Tesseract's real OCR output (2026-12-10)
    assert identify("TAKE-TWO INTERACTIVE\n\nSOFTWARE, INC.\n(NASDAQ: TTWO)\n\n— FOURTH QUARTER AND FISCAL "
                    "2025\nTAKE-TWO INTERACTIVE RESULTS & GUIDANCE SUMMARY") == ("Q4 FY2025", "earnings_presentation")


def test_identify_assumed_q4_wording():
    assert identify("SAFE HARBOR\nour results for the fourth quarter and full Fiscal Year 2026") == \
        ("Q4 FY2026", "prepared_remarks")
    assert identify("(NASDAQ: TTWO)\nFOURTH QUARTER AND FISCAL YEAR 2026 RESULTS") == \
        ("Q4 FY2026", "earnings_presentation")


def test_stage_reports_conflict_instead_of_overwriting(tmp_path, monkeypatch):
    import ttwo.collect.take_two_ir as ir
    links = load_links(Path(__file__).parents[1] / "configs/sources/take_two_ir_links.csv")
    inbox = tmp_path / "inbox"
    inbox.mkdir()
    (inbox / "Q1 FY27 Earnings Presentation.pdf").write_bytes(b"the real deck")
    other = tmp_path / "release.pdf"
    other.write_bytes(b"a different file")
    monkeypatch.setattr(ir, "pdf_pages", lambda p, **kw: [DECK])   # pretend it reads like a deck
    stats = ir.stage([other], inbox, links)
    assert len(stats["conflict"]) == 1 and not stats["staged"]
    assert (inbox / "Q1 FY27 Earnings Presentation.pdf").read_bytes() == b"the real deck"


def test_stage_reports_missing_file_and_continues(tmp_path):
    import ttwo.collect.take_two_ir as ir
    links = load_links(Path(__file__).parents[1] / "configs/sources/take_two_ir_links.csv")
    stats = ir.stage([tmp_path / "moved_away.pdf"], tmp_path / "inbox", links)
    assert len(stats["error"]) == 1 and "moved_away.pdf" in stats["error"][0]


def test_links_cover_window_and_match():
    links = load_links(Path(__file__).parents[1] / "configs/sources/take_two_ir_links.csv")
    assert len(links) == 44                       # 11 quarters x 4 documents
    assert find_link("Q1 FY2027", "prepared_remarks", links)["url"].endswith("9af093d9cb3c")
    assert find_link("AUGUST 2026", "investor_presentation", links)["call_date"] == "2026-08-07"
    assert find_link("Q3 FY2024", "prepared_remarks", links) is None   # outside our window
