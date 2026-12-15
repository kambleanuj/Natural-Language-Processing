"""Offline tests for the intent data generator, leakage filter and rule baseline."""
from ttwo.nlu.intent_data import INTENTS, TEMPLATES, generate, leakage_filter, rule_intent


def test_generation_is_deterministic_balanced_and_labelled_by_template():
    a, b = generate(30, seed=0), generate(30, seed=0)
    assert a == b and len(a) == 30 * len(INTENTS)
    assert all(r["template"].split(":")[0] == r["label"] for r in a)
    assert all("{" not in r["text"] for r in a)                      # every slot filled
    assert all(len(TEMPLATES[i]) == 20 for i in INTENTS)


def test_leakage_filter_catches_near_copies_but_not_reordered_paraphrases():
    train = [{"text": "Who is Take-Two's Chief Financial Officer now?", "label": "relationship", "template": "r:0"},
             {"text": "Who is the CFO of Take-Two?", "label": "relationship", "template": "r:1"},
             {"text": "Why did the stock fall after the delay?", "label": "semantic_explain", "template": "s:5"}]
    kept, dropped = leakage_filter(train, ["Who is Take-Two's Chief Financial Officer?"], threshold=0.6)
    assert [r["text"] for r in dropped] == ["Who is Take-Two's Chief Financial Officer now?"]
    # documented limit: a reordered paraphrase is NOT caught by character n-grams, which is why
    # templates resembling evaluation questions were also rewritten by hand
    assert "Who is the CFO of Take-Two?" in [r["text"] for r in kept]


def test_rule_intent_examples():
    assert rule_intent("Who is the CEO of Take-Two?") == "relationship"
    assert rule_intent("Why was GTA VI delayed?") == "semantic_explain"
    assert rule_intent("Do sources agree on day-one sales?") == "contradiction_check"
    assert rule_intent("What were net bookings in Q2 FY2027?") == "numeric_metric"
