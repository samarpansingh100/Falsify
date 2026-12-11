from pathlib import Path

from prepare_independent_review import OUT, main as prepare
from score_archive_proxies import main as score


if __name__ == "__main__":
    output = Path("artifacts/independent-review-larger")
    prepare(output=output, prior=OUT, limit=None)
    score(output=output, minimum_cases=401)
