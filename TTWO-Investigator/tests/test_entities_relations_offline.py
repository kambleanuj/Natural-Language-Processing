"""Offline tests for gazetteer NER, value regexes, sentence splitting and relation patterns."""
from ttwo.ingest import entities as E
from ttwo.ingest import relations as R

ROWS = [
    {"entity_id": "org:take_two", "type": "ORG", "canonical": "Take-Two Interactive Software, Inc.",
     "aliases": "Take-Two|TTWO", "note": ""},
    {"entity_id": "game:gta_vi", "type": "GAME", "canonical": "Grand Theft Auto VI", "aliases": "GTA VI|GTA 6", "note": ""},
    {"entity_id": "game:gta_v", "type": "GAME", "canonical": "Grand Theft Auto V", "aliases": "GTA V", "note": ""},
    {"entity_id": "game:nba_2k26", "type": "GAME", "canonical": "NBA 2K26", "aliases": "", "note": ""},
    {"entity_id": "label:2k", "type": "LABEL", "canonical": "2K", "aliases": "", "note": ""},
    {"entity_id": "game:toon_blast", "type": "GAME", "canonical": "Toon Blast", "aliases": "", "note": ""},
    {"entity_id": "platform:steam", "type": "PLATFORM", "canonical": "Steam", "aliases": "", "note": "case-sensitive"},
    {"entity_id": "person:strauss_zelnick", "type": "PERSON", "canonical": "Strauss Zelnick", "aliases": "Zelnick", "note": ""},
    {"entity_id": "person:karl_slatoff", "type": "PERSON", "canonical": "Karl Slatoff", "aliases": "", "note": ""},
    {"entity_id": "metric:net_bookings", "type": "METRIC", "canonical": "Net Bookings", "aliases": "net bookings", "note": ""},
    {"entity_id": "metric:revenue", "type": "METRIC", "canonical": "revenue", "aliases": "", "note": ""},
    {"entity_id": "metric:net_loss", "type": "METRIC", "canonical": "net loss", "aliases": "", "note": ""},
    {"entity_id": "metric:eps", "type": "METRIC", "canonical": "earnings per share", "aliases": "EPS", "note": ""},
]
M = E.GazetteerMatcher(ROWS)


def ids(text):
    return [(e.text, e.entity_id) for e in E.extract_entities(text, M)]


def test_aliases_link_and_longest_match_wins():
    got = ids("GTA 6 and Grand Theft Auto VI beat NBA 2K26 from 2K; GTA V is older.")
    assert ("GTA 6", "game:gta_vi") in got and ("Grand Theft Auto VI", "game:gta_vi") in got
    assert ("NBA 2K26", "game:nba_2k26") in got and ("2K", "label:2k") in got
    assert ("GTA V", "game:gta_v") in got and not any(t == "GTA V" and i == "game:gta_vi" for t, i in got)


def test_case_sensitive_short_and_flagged_aliases():
    assert ("Steam", "platform:steam") in ids("Available on Steam.")
    assert not any(i == "platform:steam" for _, i in ids("The engine lost steam."))
    assert not any(i == "label:2k" for _, i in ids("a 2k resolution"))


def test_value_normalisation():
    vals = {e.text: e.entity_id for e in E.find_values("Net Bookings were $1.60 billion, or $1,600 million; down 18%; "
                                                       "a loss of $(54) and 32.5 million units in Q2 FY2027.")}
    assert vals["$1.60 billion"] == "USD 1600000000" and vals["$1,600 million"] == "USD 1600000000"
    assert vals["18%"] == "PCT 18" and vals["32.5 million units"] == "UNITS 32500000"
    assert "Q2 FY2027" in vals


def test_subsidiary_parser_handles_both_layouts():
    ex21 = ("Name Jurisdiction of Incorporation\n2K Games, Inc.\nDelaware\nGram Games Limited United Kingdom\n"
            "Take-Two Interactive Software Vancouver ULC dba Visual Concepts Blue Shift\nBritish Columbia\n")
    assert E.parse_subsidiaries(ex21) == [("2K Games, Inc.", "Delaware"), ("Gram Games Limited", "United Kingdom"),
                                          ("Take-Two Interactive Software Vancouver ULC dba Visual Concepts Blue Shift",
                                           "British Columbia")]


def rels(text, period="Q2 FY2027"):
    return R.extract_relations(text, E.extract_entities(text, M), period)


def test_metric_value_kinds_subject_and_eps():
    r = rels("Net Bookings were $1.60 billion, compared to $1.96 billion in last year's quarter. "
             "Net bookings for Toon Blast grew 4% over last year. "
             "Net loss was $54.0 million, or $0.29 per share.")
    mv = {(x["metric"], x["value"], x["kind"], x["subject"]) for x in r if x["relation"] == "metric_value"}
    assert ("metric:net_bookings", "$1.60 billion", "level", "org:take_two_interactive_software_inc") in mv
    assert ("metric:net_bookings", "$1.96 billion", "prior", "org:take_two_interactive_software_inc") in mv
    assert ("metric:net_bookings", "4%", "change_up", "game:toon_blast") in mv
    assert ("metric:eps", "$0.29", "level", "org:take_two_interactive_software_inc") in mv \
        or ("metric:earnings_per_share", "$0.29", "level", "org:take_two_interactive_software_inc") in mv


def test_guidance_range_and_actual_are_separated():
    r = rels("We achieved Net Bookings of $1.37 billion, which was within our guidance range of $1.35 to $1.4 billion.")
    kinds = {x["value"]: x["kind"] for x in r if x["relation"] == "metric_value"}
    assert kinds["$1.37 billion"] == "level" and kinds["$1.4 billion"] == "guidance"


def test_role_must_touch_the_name():
    r = rels("The call was led by Strauss Zelnick, Chairman and Chief Executive Officer, Karl Slatoff, our President.")
    got = {(x["subject"], x["role"]) for x in r if x["relation"] == "has_role"}
    assert ("person:strauss_zelnick", "Chairman and Chief Executive Officer") in got
    assert ("person:karl_slatoff", "President") in got
    assert ("person:karl_slatoff", "Chairman and Chief Executive Officer") not in got


def test_release_date_needs_a_launch_verb_between():
    r = rels("GTA VI will now release on November 19, 2026. Label Product Platforms Release Date 2K NBA 2K26 PS5 "
             "September 5, 2025")
    got = [(x["subject"], x["date"], x["delayed"]) for x in r if x["relation"] == "release_date"]
    assert ("game:gta_vi", "November 19, 2026", False) in got
    assert not any(s == "game:nba_2k26" for s, _, _ in got)      # table row without a verb


def test_sentence_splitter_abbreviations():
    t = "Take-Two Interactive Software, Inc. reported results on Nov. 9. Net Bookings were $1.60 billion."
    assert len(R.sentences(t)) == 2
