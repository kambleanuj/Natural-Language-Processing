"""Offline tests for news-article cleaning (synthetic printed pages)."""
from collections import Counter

from ttwo.ingest.news_clean import (auto_span, override_span, publisher_repeats,
                                    select_news_lines, strip_print_lines)

BODY = [f"Take-Two said on Thursday that the game will now launch in the fall of {2026} for the console market."
        for _ in range(6)]
PAGE = "\n".join(["Features", "News", "Sign in", "Trending: Other headline here",
                  "GTA 6 delayed to November 19, 2026", "for additional polish", *BODY,
                  "ADVERTISEMENT", "Related Stories", "Some other article title",
                  *BODY[:2], "© 2026 Example Media. All rights reserved.", "Privacy Policy"])
PRINTED = ("12/11/26, 4:05 PM GTA 6 delayed to November 19, 2026 for additional polish | Example\n"
           + PAGE + "\nhttps://www.example.com/gta-6-delayed 1/2")


def doc(name="E12 - a.pdf", publisher="Example"):
    return {"doc_id": "x", "publisher": publisher, "title": "a", "text": PRINTED,
            "meta": {"original_name": name}}


def test_print_lines_removed_and_time_kept():
    st = Counter()
    keep, at, title = strip_print_lines(PRINTED.split("\n"), st)
    assert at == "12/11/26, 4:05 PM" and title.startswith("GTA 6 delayed")
    assert st["print_header"] == 1 and st["print_footer"] == 1


def test_auto_span_starts_at_headline_and_survives_mid_article_sidebar():
    lines = PAGE.split("\n")
    s, e = auto_span(lines, "GTA 6 delayed to November 19, 2026")
    assert lines[s].startswith("GTA 6 delayed")
    assert e > lines.index("Related Stories")          # a sidebar does not end the article
    assert not lines[e].startswith("©")                 # the copyright line does


def test_override_wins_and_missing_marker_falls_back():
    lines = PAGE.split("\n")
    s, e = override_span(lines, {"start_line": "GTA 6 delayed", "end_line": "ADVERTISEMENT"})
    assert lines[s].startswith("GTA 6") and lines[e] == "ADVERTISEMENT"
    assert override_span(lines, {"start_line": "not on the page", "end_line": "x"}) is None


def test_select_removes_boilerplate_and_publisher_repeats():
    st = Counter()
    pages, info = select_news_lines([(1, PRINTED)], doc(), {}, {"Some other article title"}, st)
    text = pages[0][1]
    assert "ADVERTISEMENT" not in text and "Some other article title" not in text
    assert "Features" not in text and "Privacy Policy" not in text and "12/11/26" not in text
    assert text.count("console market") == 8
    assert info["span_method"] == "auto" and info["printed_at"] == "12/11/26, 4:05 PM"


def test_publisher_repeats_need_two_pages_of_same_outlet():
    a = {"doc_id": "1", "publisher": "P", "text": "Menu line here\nunique one\nquarter)"}
    b = {"doc_id": "2", "publisher": "P", "text": "Menu line here\nunique two\nquarter)"}
    c = {"doc_id": "3", "publisher": "Q", "text": "Menu line here"}
    rep = publisher_repeats([a, b, c])
    assert rep["P"] == {"Menu line here"} and rep["Q"] == set()


def test_wrapped_tail_line_and_photo_credit():
    body = ["Take-Two said on Thursday that the game will now launch in the fall for the console market and"] * 5
    lines = ["Headline of the story here today", *body, "©Rockstar Games", *body,
             "the PC version has", "not yet been announced.", "(cku)", "Most popular articles"]
    s, e = auto_span(lines, "Headline of the story here today")
    assert lines[e] == "not yet been announced."      # photo credit did not end it; tail kept


def test_draft_rows_do_not_override():
    st = Counter()
    draft = {"E12 - a.pdf": {"start_line": "GTA 6 delayed", "end_line": "ADVERTISEMENT", "status": "draft-auto"}}
    _, info = select_news_lines([(1, PRINTED)], doc(), draft, set(), st)
    assert info["span_method"] == "auto"
    checked = {"E12 - a.pdf": {**draft["E12 - a.pdf"], "status": "checked"}}
    _, info = select_news_lines([(1, PRINTED)], doc(), checked, set(), st)
    assert info["span_method"].startswith("override")


def test_nth_start_and_safe_drop_lines():
    lines = ["Menu", "Big Headline Here", "Other", "Big Headline Here",
             *["in the quarter the company said that sales were up for the year"] * 3, "in-", "End line here."]
    assert override_span(lines, {"start_line": "2@Big Headline Here", "end_line": "End line"}) == (3, 8)
    st = Counter()
    page = "\n".join(lines)
    row = {"start_line": "2@Big Headline Here", "end_line": "End line", "drop_lines": "in-", "status": "checked"}
    pages, _ = select_news_lines([(1, page)], doc(name="n.pdf"), {"n.pdf": row}, set(), st)
    text = pages[0][1]
    assert text.count("in the quarter") == 3 and "\nin-" not in text   # short entry = exact line only
