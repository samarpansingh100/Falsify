# Falsify

Falsify is a local Chrome extension prototype that helps shoppers inspect wording and timing patterns in English reviews they have loaded on Amazon India. It shows observed evidence, not a credibility score or a judgment that a review is fake. Review text stays in the tab.

## Try the extension

Open `chrome://extensions`, enable Developer mode, then choose **Load unpacked** and select the `extension` folder. Open an Amazon India product and scroll to its reviews. Click the widget for evidence or drag it to move it. For the synthetic demo and browser fixture, open `extension-test.html` in Chrome. See [extension notes](EXTENSION.md) for limitations. Live Amazon layout compatibility is not yet verified.

## Local Python report

Fresh checkout on Windows (Python 3.13):

```powershell
py -3.13 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python report.py examples/repeated.json
.venv\Scripts\python -m pytest -q
```

Raw reviews, fitted models, local artifacts and run logs are intentionally not versioned. The extension and synthetic demo do not need those files.


Supply one product per JSON file. Give each review a stable string id, text, language, optional integer stars and ISO calendar date. The caller supplies language and filters. Only mark complete_history true for complete unfiltered coverage. Exclusion counts can overlap. Repeated wording uses a provisional 0.65 word-trigram Jaccard threshold against a representative. The two-day peak is descriptive. No shopper score is available.

The optional --research flag loads the local model and emits uncalibrated text outputs. Only load trusted joblib files. Do not interpret these outputs as probabilities of deception.

## Reproduce the experiment

Use Python 3.13. On a fresh checkout create the environment with `py -3.13 -m venv .venv` and install with `.venv\Scripts\python -m pip install -r requirements.txt`. Save the March 2026 CSV archive from [Hollenbeck and collaborators](https://bretthollenbeck.com/fake-reviews-data/) as data/reviews.zip. Training verifies the pinned SHA-256. Keep the raw data private. Commercial reuse remains unverified.

```powershell
.venv\Scripts\python train.py
.venv\Scripts\python audit.py
```

Training replaces the local baseline, hashed split manifest and metrics. Archive those before changing the experiment. Preserve the locked membership across future experiments.

## What this model measures

Both classes use five-star reviews with six or more words. The positive proxy requires a flagged product, a flagged reviewer and a date on or after observed recruitment. The comparison group requires a reviewer classified as honest. Both labels can be wrong. Ambiguous rows are excluded. Only normalized body text enters the classifier. Deletion flags, ratings, identifiers and campaign evidence never enter its features.

Of 381,734 source rows, 48,224 qualified. A deterministic product hash and disjoint time windows allocated candidates. We quarantined 36,165 rows outside their assigned window or overlapping earlier retained partitions. The retained split is approximately 77/9/14. This sacrifices coverage and may bias the sample. The audit checks dates, ASINs, reviewer IDs, review IDs, normalized text and six-word passages. Product families across ASINs, shared campaigns and paraphrases can still cross boundaries.

Three product-grouped folds within training refit word and character TF–IDF independently and purge shared identifiers and passages. Mean average precision selected regularized logistic regression with C = 0.2. Validation uses a fixed 0.5 decision threshold. The locked set has no prediction metrics.

## Release decision

Keep warnings disabled. Training F1 was 0.845 versus 0.751 on validation. Validation contained 942 positive proxies and only 150 comparisons. The model flagged 45 comparisons and missed 348 positives. Distribution shift and overfitting are both plausible. Precision here cannot predict shopper experience.

Next, inspect errors on development data, audit brand and category shortcuts, compare stricter labels and obtain independently annotated Amazon India samples. Validate semantic matching and a sample-level model separately. Freeze calibration, coverage and acceptable false-warning limits before one locked evaluation. RAG and browser model inference remain later milestones; the current extension is descriptive only.
