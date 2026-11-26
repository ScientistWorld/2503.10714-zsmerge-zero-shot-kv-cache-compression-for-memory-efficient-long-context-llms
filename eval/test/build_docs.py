"""Build the train / test document sets for the KV-cache benchmark.

Run once on a node with the LongBench archive (stdlib only):

    python -I eval/test/build_docs.py <path/to/LongBench/data.zip>

Source: THUDM/LongBench (HF revision 5e628be450b7e67fb7ae6e201bd6d8f7056f7672),
the long-context benchmark the paper evaluates on. Eight English tasks that
cover the paper's LongBench categories (summarisation, single/multi-document
QA, few-shot, code). For each task, eligible contexts are ordered by a hash of
their id; the first DOCS_PER_TASK go to the visible train set
(data/kv_docs_train.json) and the next DOCS_PER_TASK to the hidden test set
(eval/test/kv_docs_test.json, stored compressed). Train and test therefore
come from the same distribution but never share a document.

This file lives in eval/test/ because it determines which documents the test
uses.
"""
from __future__ import annotations

import base64
import hashlib
import json
import sys
import zipfile
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TASKS = ["gov_report", "multi_news", "qmsum", "qasper", "narrativeqa", "hotpotqa", "lcc", "triviaqa"]
DOCS_PER_TASK = 2
EXCERPT_CHARS = 12000
MIN_CHARS = 11000


def main() -> None:
    zpath = Path(sys.argv[1])
    z = zipfile.ZipFile(zpath)
    train, test = [], []
    for task in TASKS:
        rows = [json.loads(line) for line in z.read(f"data/{task}.jsonl").decode("utf-8").splitlines() if line.strip()]
        eligible = []
        for r in rows:
            ctx = r["context"].lstrip()
            if len(ctx) >= MIN_CHARS:
                key = hashlib.sha256(f"{task}:{r['_id']}".encode()).hexdigest()
                eligible.append((key, r["_id"], ctx[:EXCERPT_CHARS]))
        eligible.sort()
        if len(eligible) < 2 * DOCS_PER_TASK:
            raise SystemExit(f"{task}: only {len(eligible)} eligible contexts")
        for i, (_, doc_id, text) in enumerate(eligible[: 2 * DOCS_PER_TASK]):
            item = {"source": f"LongBench/{task}", "id": doc_id, "text": text}
            (train if i < DOCS_PER_TASK else test).append(item)
        print(task, "eligible", len(eligible))

    meta = {
        "source": "THUDM/LongBench data.zip @ 5e628be450b7e67fb7ae6e201bd6d8f7056f7672",
        "tasks": TASKS,
        "excerpt_chars": EXCERPT_CHARS,
    }
    train_path = ROOT / "data" / "kv_docs_train.json"
    train_path.write_text(json.dumps({**meta, "docs": train}, indent=1, ensure_ascii=False) + "\n")
    payload = base64.b64encode(zlib.compress(json.dumps(test, ensure_ascii=False).encode("utf-8"), 9)).decode()
    test_path = ROOT / "eval" / "test" / "kv_docs_test.json"
    test_path.write_text(json.dumps({**meta, "format": "zlib+base64(json list)", "n_docs": len(test),
                                     "payload": payload}) + "\n")
    print("train", len(train), "->", train_path)
    print("test", len(test), "->", test_path)


if __name__ == "__main__":
    main()
