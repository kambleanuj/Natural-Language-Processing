"""Offline tests: synthetic fixtures only, no network. They check OUR logic, not SEC's data."""
import json

import pytest

from ttwo.collect.common import (
    JsonlStore, ProvenanceDoc, get_user_agent, html_to_text, make_doc_id, normalize_text, sha256_text,
)
from ttwo.collect.sec_edgar import (
    exhibits_from_index_html, filing_dir_url, pick_ex99, primary_doc_url, rows_from_arrays, select_filings,
)

ARRAYS = {
    "accessionNumber": ["0001-24-000001", "0001-24-000002", "0001-26-000003", "0001-26-000004"],
    "filingDate":      ["2024-05-22",     "2024-02-01",     "2026-11-09",     "2026-11-10"],
    "reportDate":      ["2024-03-31",     "",               "2026-11-09",     ""],
    "form":            ["10-K",           "4",              "8-K",            "10-Q"],
    "primaryDocument": ["a.htm",          "x.xml",          "b.htm",          ""],
}


def test_rows_and_selection():
    rows = rows_from_arrays(ARRAYS)
    assert len(rows) == 4
    picked = select_filings(rows, {"10-K", "10-Q", "8-K"}, "2024-04-01")
    # Form 4 excluded by form; 10-Q excluded because it has no primary document
    assert [r["accessionNumber"] for r in picked] == ["0001-24-000001", "0001-26-000003"]
    assert picked == sorted(picked, key=lambda r: r["filingDate"])


def test_since_filter_excludes_old():
    rows = rows_from_arrays(ARRAYS)
    assert select_filings(rows, {"10-K"}, "2025-01-01") == []


def test_urls():
    row = {"accessionNumber": "0001628280-25-026694", "primaryDocument": "ttwo-20250331.htm"}
    assert filing_dir_url(row["accessionNumber"]) == \
        "https://www.sec.gov/Archives/edgar/data/946581/000162828025026694"
    assert primary_doc_url(row).endswith("/000162828025026694/ttwo-20250331.htm")


def test_pick_ex99():
    idx = {"directory": {"item": [
        {"name": "ttwo-20261109.htm"}, {"name": "ttwo-20261109xex991.htm"},
        {"name": "ex-99_2.htm"}, {"name": "ttwo-20261109_g1.jpg"}, {"name": "ex99.pdf"},
    ]}}
    assert pick_ex99(idx) == ["ttwo-20261109xex991.htm", "ex-99_2.htm"]


IXBRL = """<html><body>
<ix:header><ix:hidden>HIDDEN_FACT_12345</ix:hidden></ix:header>
<div><p>Net bookings were $1.60 billion.</p><p>GAAP net revenue was $1.50 billion.</p></div>
<script>var x = "SCRIPT_JUNK";</script><style>.a{color:red}</style>
<table><tr><td>Net&nbsp;revenue</td><td>1,500</td></tr></table>
</body></html>"""


def test_html_to_text_drops_hidden_and_scripts():
    t = html_to_text(IXBRL)
    assert "HIDDEN_FACT_12345" not in t
    assert "SCRIPT_JUNK" not in t and "color:red" not in t
    assert "Net bookings were $1.60 billion." in t
    assert "GAAP net revenue was $1.50 billion." in t
    assert "Net revenue" in t          # &nbsp; normalised to a normal space


def test_normalize_text():
    assert normalize_text("a \t b\n\n\n\n c   d") == "a b\n\nc d"


def test_provenance_ids_and_hash():
    d = ProvenanceDoc("sec_filing", "SEC", "https://x/y", "t", "2026-01-01", "lic", "Hello   world")
    assert d.text == "Hello world"
    assert d.content_sha256 == sha256_text("Hello world")
    assert d.doc_id == make_doc_id("sec_filing", "https://x/y")
    assert len(d.doc_id) == 16


def test_store_is_incremental_and_dedupes(tmp_path):
    path = tmp_path / "docs.jsonl"
    mk = lambda url, text: ProvenanceDoc("news", "p", url, "t", "", "lic", text)
    s1 = JsonlStore(path)
    assert s1.add(mk("u1", "alpha")) is True
    assert s1.add(mk("u1", "alpha changed")) is False      # same url -> same doc_id
    assert s1.add(mk("u2", "alpha")) is False              # same content, different url
    assert s1.add(mk("u3", "beta")) is True
    # a fresh store object (a later run) sees what was written and adds only new documents
    s2 = JsonlStore(path)
    assert s2.add(mk("u3", "beta")) is False
    assert s2.add(mk("u4", "gamma")) is True
    lines = [json.loads(l) for l in path.read_text().splitlines()]
    assert len(lines) == 3
    assert {d["doc_id"] for d in lines} == {make_doc_id("news", u) for u in ("u1", "u3", "u4")}


def test_user_agent_required(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)          # empty folder: no real .env can leak into the test
    monkeypatch.delenv("TTWO_USER_AGENT", raising=False)
    with pytest.raises(RuntimeError):
        get_user_agent()
    monkeypatch.setenv("TTWO_USER_AGENT", "no contact here")
    with pytest.raises(RuntimeError):
        get_user_agent()
    monkeypatch.setenv("TTWO_USER_AGENT", "Anuj Test anuj@example.com")
    assert get_user_agent().endswith("anuj@example.com")


def test_user_agent_from_dotenv(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("TTWO_USER_AGENT", raising=False)
    (tmp_path / ".env").write_text('OTHER=1\nTTWO_USER_AGENT="Test Person test@example.com"\n')
    assert get_user_agent() == "Test Person test@example.com"


# Real structure of an EDGAR "-index.html" page (trimmed from the 2024-05-16 8-K, checked 2026-12-10)
INDEX_HTML = """<html><body>
<table class="tableFile" summary="Document Format Files">
<tr><th>Seq</th><th>Description</th><th>Document</th><th>Type</th><th>Size</th></tr>
<tr><td>1</td><td>8-K</td><td><a href="/Archives/edgar/data/946581/000162828024023782/ttwo-20240516.htm">ttwo-20240516.htm</a> iXBRL</td><td>8-K</td><td>33735</td></tr>
<tr><td>2</td><td>EX-99.1</td><td><a href="/Archives/edgar/data/946581/000162828024023782/ttwo4q24earningsrelease.htm">ttwo4q24earningsrelease.htm</a></td><td>EX-99.1</td><td>694193</td></tr>
<tr><td>3</td><td>EX-2.1</td><td><a href="/x/d817256dex21.htm">d817256dex21.htm</a></td><td>EX-2.1</td><td>640164</td></tr>
<tr><td>4</td><td>EX-21.1</td><td><a href="/x/subs.htm">subs.htm</a></td><td>EX-21.1</td><td>9000</td></tr>
<tr><td>6</td><td></td><td><a href="/x/image_01a.jpg">image_01a.jpg</a></td><td>GRAPHIC</td><td>9342</td></tr>
</table>
<table class="tableFile" summary="Data Files">
<tr><th>Seq</th><th>Description</th><th>Document</th><th>Type</th><th>Size</th></tr>
<tr><td>3</td><td>XBRL SCHEMA</td><td><a href="/x/a.xsd">a.xsd</a></td><td>EX-101.SCH</td><td>1910</td></tr>
</table></body></html>"""


def test_exhibits_from_index_uses_official_type_not_filename():
    # the earnings release has no "ex99" in its file name; the Type column still finds it
    assert exhibits_from_index_html(INDEX_HTML, ("EX-99",)) == [
        ("ttwo4q24earningsrelease.htm", "EX-99.1")]
    assert exhibits_from_index_html(INDEX_HTML, ("EX-99", "EX-21")) == [
        ("ttwo4q24earningsrelease.htm", "EX-99.1"), ("subs.htm", "EX-21.1")]
