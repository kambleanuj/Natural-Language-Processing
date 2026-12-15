"""Offline tests for the news link-downloader: no network, fake responses only."""
import json

from ttwo.collect.news_fetch import (NewsFetcher, SimpleResponse, robots_verdict,
                                     write_manual_list, USER_AGENT)

URL = "https://news.example.com/2025/05/gta-delay"

ROBOTS_OPEN = "User-agent: *\nDisallow: /admin/\n"
ROBOTS_BLOCKS_AI = "User-agent: ClaudeBot\nDisallow: /\n\nUser-agent: GPTBot\nDisallow: /\n\nUser-agent: *\nAllow: /\n"
ROBOTS_BLOCKS_ALL = "User-agent: *\nDisallow: /\n"

ARTICLE_TEXT = ("Rockstar Games has delayed Grand Theft Auto VI to May 26, 2026, the company said on "
                "Friday. Take-Two Interactive confirmed the new date in a filing. ") * 12
ARTICLE_HTML = f"""<html><head><title>GTA 6 delayed to May 2026</title>
<meta property="article:published_time" content="2025-05-02T15:00:00Z"></head>
<body><nav><a href="/">Home</a> <a href="/deals">Check price GameStop</a></nav>
<article><h1>GTA 6 delayed to May 2026</h1><p>{ARTICLE_TEXT}</p></article>
<footer>Copyright footer text</footer></body></html>"""


def test_robots_open_site_is_fetched():
    v = robots_verdict(ROBOTS_OPEN, 200, URL)
    assert v.fetch


def test_robots_ai_block_goes_to_manual_even_if_we_are_allowed():
    v = robots_verdict(ROBOTS_BLOCKS_AI, 200, URL)
    assert not v.fetch and "ClaudeBot" in v.blocked_ai and "GPTBot" in v.blocked_ai


def test_robots_disallow_all_and_unreadable():
    assert not robots_verdict(ROBOTS_BLOCKS_ALL, 200, URL).fetch
    assert not robots_verdict(None, 403, URL).fetch       # forbidden robots.txt: don't guess
    assert robots_verdict(None, 404, URL).fetch           # no robots.txt: allowed by the standard


class FakeWeb:
    def __init__(self, pages):
        self.pages, self.calls = pages, []

    def __call__(self, url):
        self.calls.append(url)
        status, body = self.pages.get(url, (404, ""))
        return SimpleResponse(status, body, url)


def make_fetcher(tmp_path, pages):
    web = FakeWeb(pages)
    sleeps = []
    f = NewsFetcher(tmp_path, get=web, sleep=sleeps.append, min_interval=5.0)
    return f, web, sleeps


def row(url=URL, **kw):
    return {"event": "E9", "outlet": "Example News", "url": url, "published": "2025-05-02", **kw}


def test_full_fetch_stores_raw_html_and_clean_text(tmp_path):
    f, web, sleeps = make_fetcher(tmp_path, {
        "https://news.example.com/robots.txt": (200, ROBOTS_OPEN), URL: (200, ARTICLE_HTML)})
    res = f.process(row())
    assert res["status"] == "added", res
    doc = json.loads((tmp_path / "docs.jsonl").read_text().splitlines()[0])
    assert "May 26, 2026" in doc["text"]
    assert "Check price GameStop" not in doc["text"]        # navigation removed
    assert doc["meta"]["page_date"].startswith("2025-05-02")
    assert doc["meta"]["metadata_problems"] == []
    assert (tmp_path / "html" / f"{doc['doc_id']}.html").read_text() == ARTICLE_HTML
    assert sleeps and all(s <= 5.0 for s in sleeps)       # the second request waited
    # second run: nothing is fetched again
    n = len(web.calls)
    assert f.process(row())["status"] == "skipped" and len(web.calls) == n


def test_ai_blocking_site_is_never_fetched(tmp_path):
    f, web, _ = make_fetcher(tmp_path, {
        "https://news.example.com/robots.txt": (200, ROBOTS_BLOCKS_AI), URL: (200, ARTICLE_HTML)})
    res = f.process(row())
    assert res["status"] == "manual" and URL not in web.calls
    assert write_manual_list([res], tmp_path / "manual.csv") == 1


def test_paywall_short_text_goes_to_manual(tmp_path):
    paywall = "<html><body><article><p>Subscribe to read this article.</p></article></body></html>"
    f, _, _ = make_fetcher(tmp_path, {
        "https://news.example.com/robots.txt": (200, ROBOTS_OPEN), URL: (200, paywall)})
    res = f.process(row())
    assert res["status"] == "manual" and "chars" in res["reason"]
    assert not (tmp_path / "docs.jsonl").exists() or (tmp_path / "docs.jsonl").read_text() == ""


def test_403_and_429_are_not_retried(tmp_path):
    url2 = "https://news.example.com/other"
    f, web, _ = make_fetcher(tmp_path, {
        "https://news.example.com/robots.txt": (200, ROBOTS_OPEN), URL: (429, ""), url2: (200, ARTICLE_HTML)})
    assert f.process(row())["status"] == "manual"
    assert f.process(row(url2))["status"] == "manual"       # whole site paused after a 429
    assert web.calls.count(URL) == 1 and url2 not in web.calls


def test_google_news_links_and_hand_saved_rows(tmp_path):
    f, web, _ = make_fetcher(tmp_path, {})
    assert f.process(row("https://news.google.com/rss/articles/abc"))["status"] == "manual"
    assert f.process(row(saved_as="pdf"))["status"] == "skipped"
    assert web.calls == []


def test_date_mismatch_is_flagged_not_hidden(tmp_path):
    f, _, _ = make_fetcher(tmp_path, {
        "https://news.example.com/robots.txt": (200, ROBOTS_OPEN), URL: (200, ARTICLE_HTML)})
    res = f.process(row(published="2025-05-03"))
    assert res["status"] == "added" and res["problems"]


def test_user_agent_is_honest_and_has_no_email():
    assert "research" in USER_AGENT and "Mozilla" not in USER_AGENT and "@" not in USER_AGENT
