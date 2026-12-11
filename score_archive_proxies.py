import json
from pathlib import Path

import numpy as np
from scipy.stats import beta

from prepare_independent_review import source, OUT
from train import digest, label
from finetune import AutoModelForSequenceClassification, AutoTokenizer, evaluate, score
import hashlib


def strict_label(row):
    proxy = label(row)
    rule = (row["reviewer_labeled_fake"], row["reviewer_labeled_honest"])
    if proxy == 1 and rule == ("1.0", "0.0"):
        return 1
    if proxy == 0 and rule == ("0.0", "1.0"):
        return 0
    return None


def main(output=OUT, minimum_cases=400):
    for filename, expected in json.loads((output/"freeze.json").read_text()).items():
        with Path(filename).open("rb") as file:
            if hashlib.file_digest(file, "sha256").hexdigest() != expected:
                raise ValueError(f"Frozen input changed: {filename}")
    key = json.loads((output/"private-key.json").read_text())
    packet = {r["review_hash"]: r for r in key.values()}
    labels = {}
    for row in source():
        key_hash = digest(row["review_id"])
        if key_hash in packet:
            value = strict_label(row)
            if key_hash in labels and labels[key_hash] != value:
                value = None
            labels[key_hash] = value
    assert labels.keys() == packet.keys() and len(packet) >= minimum_cases
    cases = [k for k in packet if labels[k] is not None]
    y = np.array([labels[k] for k in cases])
    result = dict(total=len(packet), positives=int((y==1).sum()), negatives=int((y==0).sum()),
                  unclear=len(packet)-len(cases), reports={})
    if len(set(y)) == 2:
        cp = "artifacts/finetune-v2/checkpoint"
        tok = AutoTokenizer.from_pretrained(cp, local_files_only=True)
        model = AutoModelForSequenceClassification.from_pretrained(cp, local_files_only=True).cuda()
        values = evaluate(model, tok, [packet[k] for k in cases])
        for name, folder in [("previous","v2-error-analysis"),("adjusted","v2-recall-audit")]:
            cutoff = json.loads((OUT.parent/folder/"metrics.json").read_text())["distilbert"]["threshold"]
            report = score(y, values, cutoff)
            fp, n = report["false_positives"], report["comparisons"]
            report.update(threshold=cutoff, detected=int(((y==1)&(values>=cutoff)).sum()),
                          fpr_upper_95=float(beta.ppf(.95, fp+1, n-fp)) if fp<n else 1.0)
            result["reports"][name] = report
    with (output/"strict-proxy-results.json").open("x") as file:
        json.dump(result,file,indent=2)
    print(json.dumps(result,indent=2))


if __name__ == "__main__":
    main()
