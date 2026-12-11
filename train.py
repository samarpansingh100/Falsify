"""Offline research baseline. Never evaluate the locked partition here."""

import csv
import hashlib
import io
import json
import re
import unicodedata
import zipfile
from collections import Counter
from datetime import date
from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import FeatureUnion, Pipeline
from threadpoolctl import threadpool_limits

URL = "https://bretthollenbeckcom.wordpress.com/wp-content/uploads/2026/03/public_reviews_dataset_cleaned.csv_.zip"
SHA = "d8021fa8adb8664324eee2645d14a740e182ec778ef2be423f804a5fa4c5e7a8"
OUT = Path("artifacts")


def digest(s):
    return hashlib.sha256(s.encode()).hexdigest()


def norm(s):
    return " ".join(re.findall(r"\w+", unicodedata.normalize("NFKC", s).casefold()))


def label(r):
    if r["review_rating"] != "5":
        return None
    fake, honest = r["reviewer_classified_fake"], r["reviewer_classified_honest"]
    if (
        (fake, honest) == ("True", "False")
        and r["fake_review_product"] == "True"
        and r["fake_review_campaign_start_date"]
    ):
        if date.fromisoformat(r["review_date"]) >= date.fromisoformat(
            r["fake_review_campaign_start_date"]
        ):
            return 1
    if (fake, honest) == ("False", "True"):
        return 0
    return None


def tokens(row):
    # Purge shared identifiers and copied passages across boundaries.
    for k in ("product", "user", "id", "text"):
        yield k + ":" + row[k]
    words = row["text"].split()
    for i in range(len(words) - 5):
        yield digest(" ".join(words[i : i + 6]))[:20]


def purge(earlier, later):
    forbidden = {t for r in earlier for t in tokens(r)}
    return [r for r in later if not any(t in forbidden for t in tokens(r))]


def partition(r):
    # Independent hash allocation followed by disjoint calendar windows.
    n = int(digest(r["product"])[:8], 16) % 100
    period = 0 if r["day"] < "2020-06-01" else 1 if r["day"] < "2020-07-01" else 2
    bucket = 0 if n < 32 else 1 if n < 58 else 2
    return (
        ("train", "validation", "locked")[period] if period == bucket else "quarantine"
    )


def read():
    path = Path("data/reviews.zip")
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != SHA:
            raise ValueError("Archive differs from pinned March 2026 release")
    counts = Counter()
    rows = []
    seen = set()
    with zipfile.ZipFile(path) as z, z.open("public_reviews_dataset_cleaned.csv") as f:
        for r in csv.DictReader(io.TextIOWrapper(f, encoding="utf-8", newline="")):
            counts["source"] += 1
            y = label(r)
            if y is None:
                continue
            body = norm(r["review_text"])
            if len(body.split()) < 6 or not all(
                r[k] for k in ("asin", "reviewer_id", "review_id", "review_date")
            ):
                continue
            if r["review_id"] in seen:
                continue
            seen.add(r["review_id"])
            rows.append(
                dict(
                    product=r["asin"],
                    user=r["reviewer_id"],
                    id=r["review_id"],
                    day=r["review_date"],
                    text=body,
                    y=y,
                )
            )
    counts["eligible"] = len(rows)
    return rows, counts


def model(c):
    features = FeatureUnion(
        [
            (
                "word",
                TfidfVectorizer(
                    ngram_range=(1, 2), min_df=4, max_features=18000, sublinear_tf=True
                ),
            ),
            (
                "char",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(3, 5),
                    min_df=6,
                    max_features=24000,
                    sublinear_tf=True,
                ),
            ),
        ]
    )
    return Pipeline(
        [
            ("features", features),
            (
                "classifier",
                LogisticRegression(
                    alpha=1 / c, class_weight="balanced", max_iter=500, random_state=42
                ),
            ),
        ]
    )


def fit(rows, c):
    return model(c).fit([r["text"] for r in rows], [r["y"] for r in rows])


def metrics(m, rows):
    y = np.array([r["y"] for r in rows])
    if len(set(y)) != 2:
        raise ValueError("Need both proxy classes")
    p = m.predict_proba([r["text"] for r in rows])[:, 1]
    pred = p >= 0.5
    tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
    return dict(
        n=len(rows),
        positive=int(y.sum()),
        precision=precision_score(y, pred, zero_division=0),
        recall=recall_score(y, pred, zero_division=0),
        f1=f1_score(y, pred, zero_division=0),
        average_precision=average_precision_score(y, p),
        prevalence=float(y.mean()),
        false_positive_rate=float(fp / (fp + tn)),
    )


def main():
    OUT.mkdir(exist_ok=True)
    rows, counts = read()
    train = [r for r in rows if partition(r) == "train"]
    val = purge(train, [r for r in rows if partition(r) == "validation"])
    locked = purge(train + val, [r for r in rows if partition(r) == "locked"])
    assignment = {
        r["id"]: name
        for name, group in [("train", train), ("validation", val), ("locked", locked)]
        for r in group
    }
    with (OUT / "splits.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["review_hash", "split"])
        for r in rows:
            name = assignment.get(r["id"], "quarantine")
            counts[name] += 1
            writer.writerow([digest(r["id"]), name])
    print(counts, flush=True)
    cv = {c: [] for c in (0.2, 1.0)}
    folds = StratifiedGroupKFold(3, shuffle=True, random_state=42)
    for a, b in folds.split(
        train, [r["y"] for r in train], [r["product"] for r in train]
    ):
        tr = [train[i] for i in a]
        va = purge(tr, [train[i] for i in b])
        for c in cv:
            result = metrics(fit(tr, c), va)
            cv[c].append(result)
            print(c, result, flush=True)
    best = max(cv, key=lambda c: np.mean([m["average_precision"] for m in cv[c]]))
    m = fit(train, best)
    report = dict(
        version="research-0.1",
        source=URL,
        revision="March 2026",
        sha256=SHA,
        acquired="2026-12-10",
        rights="Commercial reuse unverified",
        counts=dict(counts),
        target="Five-star campaign proxy v1, see train.label",
        cv=cv,
        C=best,
        training=metrics(m, train),
        validation=metrics(m, val),
        locked_evaluated=False,
        release_enabled=False,
        code_sha256=digest(Path(__file__).read_text()),
    )
    (OUT / "metrics.json").write_text(json.dumps(report, indent=2))
    joblib.dump(m, OUT / "baseline.joblib", compress=3)
    print(report["validation"])


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
