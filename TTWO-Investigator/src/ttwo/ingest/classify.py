"""Automatic document-type classification (section A).

Why it is needed: documents uploaded in the demo arrive WITHOUT metadata. The system must
decide on its own whether a file is a 10-Q, a press release, an investor deck or a news story,
because retrieval and contradiction rules depend on it (a 10-Q is audited-quality GAAP data;
a news article may use "revenue" loosely).

Labels (9 classes) come from trustworthy metadata: SEC form types (official), IR documents
identified by content when imported and named by Anuj when downloading, news items collected
by hand. One correction: the 8-K exhibit of 2025-09-10 is an investor presentation, not a
press release (checked by reading its first page), see LABEL_OVERRIDES.

Fairness rule (no leakage): SEC texts start with an EDGAR wrapper line such as
"EX-99.1 6 d818250dex991.htm" that literally names the type. It is removed before
classification, otherwise the model would read the answer instead of the document.

Models compared (all trained and evaluated by experiments/a_doc_classification.py):
  majority   always the most frequent class (floor)
  rules      hand-written keyword rules (what a person would try first)
  tfidf_lr   TF-IDF over word 1-2-grams + multinomial logistic regression
TF-IDF: weight(t, d) = (1 + log tf(t, d)) * (log((1 + N) / (1 + df(t))) + 1), rows L2-normalised.
Logistic regression: P(class k | x) = softmax(W x + b)_k, trained by minimising cross-entropy
with L2 penalty (C = inverse regularisation strength).
"""
from __future__ import annotations

import re

LABELS = ["10-K", "10-Q", "8-K", "press_release", "subsidiary_list", "earnings_presentation",
          "investor_presentation", "prepared_remarks", "news_article"]

DOC_TYPE_TO_LABEL = {
    "10-K": "10-K", "10-Q": "10-Q", "8-K": "8-K", "8-K/EX-99.1": "press_release",
    "earnings_release": "press_release", "10-K/EX-21.1": "subsidiary_list",
    "earnings_presentation": "earnings_presentation", "investor_presentation": "investor_presentation",
    "prepared_remarks": "prepared_remarks", "news_article": "news_article",
}
# (source_type, published) -> label, for documents whose filing type does not match content.
LABEL_OVERRIDES = {("sec_filing", "2025-09-10"): "investor_presentation"}

HEAD_CHARS = 5000          # the beginning of a document says most about its type

_EDGAR_WRAPPER = re.compile(r"^\s*(?:EX-[\d.]+|8-K|10-K|10-Q)\s+\d+\s+\S+\.htm\b", re.I)


def gold_label(doc: dict) -> str:
    key = (doc["source_type"], doc.get("published", ""))
    if key in LABEL_OVERRIDES and doc["norm"]["doc_type"] == "8-K/EX-99.1":
        return LABEL_OVERRIDES[key]
    return DOC_TYPE_TO_LABEL[doc["norm"]["doc_type"]]


def model_text(text: str) -> str:
    """What the classifier sees: the first HEAD_CHARS characters without the EDGAR wrapper."""
    return _EDGAR_WRAPPER.sub("", text, count=1)[:HEAD_CHARS]


def rule_baseline(text: str) -> str:
    """Keyword rules, checked in order: the baseline a person writes first.

    Form names are only searched in the first 600 characters (the cover): decks and press
    releases mention "our Annual Report on Form 10-K" in their legal disclaimer, and a first
    version of these rules that searched everywhere was wrong for 45 of 131 documents.
    """
    t = model_text(text).lower()
    top = t[:600]
    if "form 10-k" in top or "annual report pursuant to section 13" in top:
        return "10-K"
    if "form 10-q" in top or "quarterly report pursuant to section 13" in top:
        return "10-Q"
    if "form 8-k" in top or "current report pursuant to section 13" in top:
        return "8-K"
    if "subsidiaries of" in top or ("jurisdiction" in top and "incorporation" in top):
        return "subsidiary_list"
    if "for immediate release" in top:
        return "press_release"
    if "prepared remarks" in t[:1500] or "conference call" in t[:1500] or "safe harbor" in top:
        return "prepared_remarks"
    if "nasdaq: ttwo" in t[:300] and "quarter" not in t[:300]:
        return "investor_presentation"
    if "quarter" in top and "results" in top:
        return "earnings_presentation"
    return "news_article"
