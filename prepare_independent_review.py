import csv, hashlib, io, json, random, zipfile
from pathlib import Path
from train import digest, norm, tokens

OUT = Path("artifacts/independent-review")
def source():
    with zipfile.ZipFile("data/reviews.zip") as archive:
        with archive.open("public_reviews_dataset_cleaned.csv") as file:
            yield from csv.DictReader(io.TextIOWrapper(file, encoding="utf8"))

def main(output=OUT, prior=None, limit=400):
    with open("artifacts/splits.csv", newline="") as file:
        used = {r["review_hash"]: r["split"] for r in csv.DictReader(file)
                if r["split"] != "quarantine"}
    if prior is not None:
        previous = json.loads((prior/"private-key.json").read_text())
        used.update({r["review_hash"]: "previous_archive" for r in previous.values()})
    products, reviewers, passages = set(), set(), set()
    for r in source():
        split = used.get(digest(r["review_id"]))
        if split:
            products.add(r["asin"])
            reviewers.add(r["reviewer_id"])
        if split in {"train", "validation", "previous_archive"}:
            passages.update(tokens(dict(product=r["asin"], user=r["reviewer_id"],
                                        id=r["review_id"], text=norm(r["review_text"]))))
    pool = {}
    for r in source():
        if r["asin"] in products or r["reviewer_id"] in reviewers:
            continue
        if not all(r[k] for k in ("asin", "review_id", "reviewer_id", "review_text")) or r["review_rating"] != "5":
            continue
        body = norm(r["review_text"])
        if len(body.split()) < 6:
            continue
        keys = set(tokens(dict(product=r["asin"], user=r["reviewer_id"],
                               id=r["review_id"], text=body)))
        if passages.isdisjoint(keys):
            pool.setdefault(r["asin"], {})[r["review_id"]] = (r, keys)
    rng = random.Random(20261211)
    order = sorted(pool)
    rng.shuffle(order)
    cases = []
    reserved = set()
    for product in order:
        choices = list(pool[product].values())
        rng.shuffle(choices)
        for r, keys in choices:
            if reserved.isdisjoint(keys):
                reserved.update(keys)
                cases.append(r)
                break
        if len(cases) == limit:
            break
    output.mkdir(exist_ok=False, parents=True)
    with (output/"review-packet.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["case_id","review","label","evidence","notes"])
        for i,r in enumerate(cases,1):
            raw = r["review_text"].strip()
            if raw.startswith(("=", "+", "-", "@")):
                raw = "'" + raw
            writer.writerow([f"R{i:04}",raw,"","",""])
    key = {f"R{i:04}": dict(review_hash=digest(r["review_id"]), text=norm(r["review_text"])) for i,r in enumerate(cases,1)}
    (output/"private-key.json").write_text(json.dumps(key))
    freeze = [Path("artifacts/finetune-v2/checkpoint/model.safetensors"),
              Path("artifacts/v2-error-analysis/metrics.json"), Path("artifacts/v2-recall-audit/metrics.json"),
              Path("artifacts/splits.csv")]
    with (output/"freeze.json").open("w") as file:
        fingerprints = json.loads((prior/"freeze.json").read_text()) if prior else {
            str(p):hashlib.file_digest(p.open("rb"),"sha256").hexdigest() for p in freeze}
        json.dump(fingerprints,file,indent=2)
    print(len(cases), "reviews on unique products from",len(pool),"eligible products")
if __name__ == "__main__":
    main()
