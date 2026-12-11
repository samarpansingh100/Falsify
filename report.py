"""Analyze one loaded product sample locally. No network or public score."""

import argparse
import json
from collections import Counter, defaultdict
from datetime import date, timedelta
from pathlib import Path
from statistics import median

import joblib

from train import norm


def shingles(text):
    w = text.split()
    return {tuple(w[i : i + 3]) for i in range(len(w) - 2)}


def analyze(sample, model=None):
    rows = sample["reviews"]
    seen = set()
    excluded = Counter()
    eligible = {}
    dates = defaultdict(list)
    ratings = Counter()
    for r in rows:
        key = r.get("id")
        if not isinstance(key, str) or not key.strip():
            excluded["missing_id"] += 1
            continue
        if key in seen:
            excluded["duplicate_card"] += 1
            continue
        seen.add(key)
        if r.get("stars") in range(1, 6):
            ratings[str(r["stars"])] += 1
        try:
            day = date.fromisoformat(r.get("date", ""))
            if day.isoformat() != r["date"]:
                raise ValueError()
            dates[day].append(key)
        except (ValueError, TypeError):
            excluded["missing_or_coarse_date"] += 1
        body = norm(r.get("text") or "")
        if r.get("language") != "en":
            excluded["unsupported_or_unknown_language"] += 1
        elif len(body.split()) < 6:
            excluded["short_text"] += 1
        else:
            eligible[key] = (body, r["text"][:180])
    groups = []
    index = defaultdict(set)
    for key, (body, excerpt) in sorted(eligible.items()):
        parts = shingles(body)
        candidates = sorted(set().union(*(index[p] for p in parts)))
        for i in candidates:
            ref, members = groups[i]
            if len(parts & ref) / len(parts | ref) >= 0.65:
                members.append(key)
                break
        else:
            for part in parts:
                index[part].add(len(groups))
            groups.append((parts, [key]))
    matches = [
        dict(ids=ids, examples=[eligible[k][1] for k in ids[:2]])
        for _, ids in groups
        if len(ids) > 1
    ]
    repeated = {k for g in matches for k in g["ids"]}
    timing = None
    if dates:
        days = sorted(dates)
        start = max(
            days,
            key=lambda d: len(dates[d]) + len(dates.get(d + timedelta(days=1), [])),
        )
        end = start + timedelta(days=1)
        ids = dates[start] + dates.get(end, [])
        timing = dict(
            reason="Largest observed two-day count. Promotions can also concentrate reviews.",
            start=str(start),
            end=str(end),
            count=len(ids),
            eligible=sum(map(len, dates.values())),
            ids=ids,
            repeated_ids=sorted(repeated.intersection(ids)),
            baseline=None,
        )
        if (
            sample.get("complete_history")
            and not sample.get("filters")
            and not excluded["missing_or_coarse_date"]
            and (start - days[0]).days >= 28
        ):
            windows = [
                sum(len(dates.get(start - timedelta(days=i + j), [])) for j in (0, 1))
                for i in range(1, 28, 2)
            ]
            center = median(windows)
            timing["baseline"] = dict(
                previous_two_day_windows=len(windows),
                median=center,
                mad=median(abs(n - center) for n in windows),
            )
    out = dict(
        schema=1,
        product=sample.get("product"),
        filters=sample.get("filters", []),
        status="unavailable"
        if not seen
        else "descriptive"
        if eligible or timing
        else "insufficient_evidence",
        score=None,
        evidence_strength="unvalidated",
        reason="No validated product-level model.",
        loaded=len(rows),
        unique=len(seen),
        excluded=dict(excluded),
        ratings=dict(ratings),
        repetition=dict(
            reason="Similar wording can include shared product specifications.",
            count=len(repeated),
            eligible=len(eligible),
            groups=matches,
        ),
        timing=timing,
        model_version=None,
    )
    if model is not None and eligible:
        p = model.predict_proba([v[0] for v in eligible.values()])[:, 1]
        out["model_version"] = "research-0.1"
        out["research_only_uncalibrated_proxy_outputs"] = dict(
            zip(eligible, map(float, p))
        )
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("sample", type=Path)
    parser.add_argument(
        "--research",
        action="store_true",
        help="Include experimental text outputs from the locally trained model",
    )
    args = parser.parse_args()
    model = joblib.load("artifacts/baseline.joblib") if args.research else None
    print(
        json.dumps(
            analyze(json.loads(args.sample.read_text(encoding="utf-8-sig")), model),
            indent=2,
        )
    )
