"""Compare per-document errors of the sealed evaluator (short run) with the
full job-2 runs: the seal must not change any reference number."""
import json
import sys
from pathlib import Path

H = Path(__file__).resolve().parent
new = json.loads(Path(sys.argv[1]).read_text())
olds = [json.loads((H / f).read_text()) for f in sys.argv[2:]]
old_methods = {}
for o in olds:
    old_methods.update(o["methods"])
ok = True
for exp, vals in new["eviction_per_doc"].items():
    ref = olds[0]["eviction_per_doc"][exp][: len(vals)]
    d = max(abs(a - b) for a, b in zip(vals, ref))
    print(f"eviction {exp}: max |diff| {d:.2e}")
    ok &= d < 1e-6
for m, block in new["methods"].items():
    if "failed" in block:
        print(f"{m}: FAILED ({block['failed'].splitlines()[0][:160]})")
        continue
    src = old_methods.get(m if m != "zsmerge_chatty" else "zsmerge")
    for exp, vals in block.items():
        if src is None or exp not in src:
            print(f"{m} {exp}: {['%.5f' % v for v in vals]} (no earlier run)")
            continue
        d = max(abs(a - b) for a, b in zip(vals, src[exp][: len(vals)]))
        print(f"{m} {exp}: max |diff| vs job 2 {d:.2e}")
        ok &= d < 1e-6
print("IDENTICAL" if ok else "DIFFERENT")
