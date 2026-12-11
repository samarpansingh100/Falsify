"""Compare the two frozen DistilBERT thresholds after independent review."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.stats import beta

OUT = Path("artifacts/independent-review")


def load_labels(path, expected):
    with path.open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    labels = {}
    for row in rows:
        case = row["case_id"]
        label = row["label"].strip().lower()
        if case in labels or label not in {"supported_manipulation", "supported_ordinary", "unclear"}:
            raise ValueError(f"Duplicate case or invalid label for {case}")
        if label != "unclear" and not row["evidence"].strip():
            raise ValueError(f"Missing evidence for {case}")
        labels[case] = label
    if labels.keys() != expected:
        raise ValueError("Submit exactly one rating for each case")
    return labels


def main():
    key = json.loads((OUT/"private-key.json").read_text())
    for filename, expected in json.loads((OUT/"freeze.json").read_text()).items():
        with Path(filename).open("rb") as file:
            if hashlib.file_digest(file, "sha256").hexdigest() != expected:
                raise ValueError(f"Frozen input changed: {filename}")
    left = load_labels(OUT/"reviewer-a.csv", key.keys())
    right = load_labels(OUT/"reviewer-b.csv", key.keys())
    truth = {"supported_manipulation":1, "supported_ordinary":0}
    cases = [case for case in key if left[case] == right[case] and left[case] in truth]
    y = np.array([truth[left[case]] for case in cases])
    if len(set(y)) < 2:
        raise ValueError("Both evidence-backed classes are required to measure recall and false positives")
    from finetune import AutoTokenizer, AutoModelForSequenceClassification, evaluate, score
    checkpoint = "artifacts/finetune-v2/checkpoint"
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(checkpoint, local_files_only=True).cuda()
    values = evaluate(model, tokenizer, [key[case] for case in cases])
    reports = {}
    for name, filename in [("previous","v2-error-analysis"), ("adjusted","v2-recall-audit")]:
        threshold = json.loads((OUT.parent/filename/"metrics.json").read_text())["distilbert"]["threshold"]
        report = score(y, values, threshold)
        fp, n = report["false_positives"], report["comparisons"]
        report["fpr_upper_95"] = float(beta.ppf(.95, fp+1,n-fp)) if fp < n else 1.0
        reports[name] = report
    result = dict(total=len(key),scored=len(cases),excluded=len(key)-len(cases),
                  reviewer_agreement=sum(left[k]==right[k] for k in key)/len(key),reports=reports)
    with (OUT/"independent-results.json").open("x") as file:
        json.dump(result,file,indent=2)
    print(json.dumps(result,indent=2))


if __name__ == "__main__":
    main()
