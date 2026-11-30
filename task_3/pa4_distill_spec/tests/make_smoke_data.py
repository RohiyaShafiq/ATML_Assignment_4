"""Creates FAKE gsm8k_*_locked files (arithmetic word problems) so the pipeline can be smoke-tested offline.
Usage: python tests/make_smoke_data.py <data_repo_copy>   -- never run this on the real data repo."""
import gzip, json, random, sys
from pathlib import Path
repo = Path(sys.argv[1]); out = repo / "data" / "public_locked"; out.mkdir(parents=True, exist_ok=True)
rng = random.Random(0)
def mk(n, split):
    rows = []
    for i in range(n):
        a, b = rng.randint(2, 90), rng.randint(2, 90)
        rows.append({"order": i, "source_row_index": i, "source_sha256": "fake",
                     "example": {"question": f"Tom has {a} apples and buys {b} more. How many apples does he have now?",
                                 "answer": f"{a}+{b}={a+b}\n#### {a+b}"}})
    with gzip.open(out / f"gsm8k_{split}_locked.jsonl.gz", "wt") as f:
        for r in rows: f.write(json.dumps(r) + "\n")
mk(500, "train"); mk(60, "test"); print("fake data written to", out)
