"""Keyword classification rules tests."""

from __future__ import annotations

from tapal.classify_rules import classify, RULES


def test_crime_keywords():
    assert classify("Police arrested man for murder", "") == "crime"
    assert classify("Theft reported in Panaji", "") == "crime"
    assert classify("Stalking case booked", "") == "crime"


def test_accident_keywords():
    assert classify("Two vehicles crash on highway", "") == "accident"
    assert classify("Woman drown in pool", "") == "accident"
    assert classify("Man died in collision", "") == "accident"


def test_govt_scheme_keywords():
    assert classify("New subsidy scheme for farmers", "") == "govt_scheme"
    assert classify("Yojana launched by government", "") == "govt_scheme"
    assert classify("Tender notice for road work", "") == "govt_scheme"
    assert classify("New policy on IT investment", "") == "govt_scheme"


def test_civic_keywords():
    assert classify("Water supply disrupted in Margao", "") == "civic"
    assert classify("Power shutdown scheduled", "") == "civic"
    assert classify("Road repair underway", "") == "civic"
    assert classify("Garbage collection issue", "") == "civic"
    assert classify("Panchayat meeting held", "") == "civic"


def test_tourism_weather_politics_economy():
    assert classify("Beach shack opens in Calangute", "") == "tourism"
    assert classify("Tourist arrivals rise", "") == "tourism"
    assert classify("Heavy rain and monsoon floods", "") == "weather"
    assert classify("BJP minister speaks at election rally", "") == "politics"
    assert classify("Congress MLA demands action", "") == "politics"
    assert classify("Bank cooperative business loan", "") == "economy"


def test_default_other():
    assert classify("Something unrelated to goa", "") == "other"
    assert classify("", "") == "other"


def test_snippet_also_matched():
    assert classify("Headline", "police arrested a suspect") == "crime"


def test_word_boundaries():
    """Keywords match as whole words, not substrings."""
    assert classify("Crimean situation unclear", "") == "other"  # "crime" inside "crimean"
    assert classify("Cooperative bank merger", "") == "economy"  # "cooperative" whole word
    assert classify("Non-performing assets of cooperative sector down to 7%: Shirodkar", "") == "economy"
    assert classify("Final match today", "") == "culture_sports"  # "match" whole word
    assert classify("ISL final", "") == "culture_sports"


def test_culture_sports_category():
    assert classify("ISL football match today", "") == "culture_sports"
    assert classify("Cricket tournament cup", "") == "culture_sports"
    assert classify("Musical festival fair", "") == "culture_sports"


def test_rules_non_empty():
    assert len(RULES) == 10
    assert "environment" in {cat for cat, _ in RULES}
    assert all(cat and kws for cat, kws in RULES)
    assert "culture_sports" in {cat for cat, _ in RULES}
