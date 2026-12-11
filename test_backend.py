import json
from pathlib import Path

from report import analyze
from train import label, norm, purge


def sample(name):
    return json.loads(Path("examples", name + ".json").read_text())


def test_repetition_and_duplicate_cards():
    s = sample("repeated")
    s["reviews"].append(s["reviews"][0])
    r = analyze(s)
    assert r["unique"] == 3 and r["loaded"] == 4
    assert r["repetition"]["count"] == 2
    assert r["timing"]["repeated_ids"] == ["a", "b"]
    assert r["score"] is None
    assert "research_only_uncalibrated_proxy_outputs" not in r


def test_sale():
    r = analyze(sample("sale"))
    assert r["timing"]["count"] == 3 and r["timing"]["baseline"] is None
    assert r["score"] is None and r["repetition"]["count"] == 0


def test_sparse():
    r = analyze(sample("sparse"))
    assert r["status"] == "insufficient_evidence" and r["timing"] is None
    assert analyze({"reviews": []})["status"] == "unavailable"


def test_unknown_language():
    s = sample("repeated")
    for r in s["reviews"]:
        r.pop("language")
    assert analyze(s)["repetition"]["eligible"] == 0


def test_proxy():
    r = dict(
        review_rating="5",
        reviewer_classified_fake="True",
        reviewer_classified_honest="False",
        fake_review_product="True",
        fake_review_campaign_start_date="2020-02-01",
        review_date="2020-03-01",
    )
    assert label(r) == 1
    assert label(dict(r, review_date="2020-01-01")) is None
    assert label(dict(r, review_rating="1")) is None
    assert label(dict(r, reviewer_classified_honest="True")) is None
    assert (
        label(
            dict(r, reviewer_classified_fake="False", reviewer_classified_honest="True")
        )
        == 0
    )


def test_purge():
    a = dict(id="a", product="A", user="1", text=norm("One two three four five SIX!"))
    b = dict(id="b", product="B", user="2", text="different words here")
    assert purge(
        [a],
        [
            b,
            dict(b, user="1"),
            dict(b, product="A"),
            dict(b, text=a["text"] + " seven"),
        ],
    ) == [b]


def test_timing_baseline_requires_history():
    s = sample("sale")
    s["reviews"].append(dict(s["reviews"][0], id="early", date="2026-02-01"))
    s.update(complete_history=True)
    assert analyze(s)["timing"]["baseline"] is None
    s["filters"] = []
    assert analyze(s)["timing"]["baseline"]["median"] == 0
