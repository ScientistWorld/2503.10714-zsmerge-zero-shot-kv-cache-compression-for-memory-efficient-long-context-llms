from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict


def load_json(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--zsmerge", default="outputs/zsmerge_attention.json")
    parser.add_argument("--eviction", default="outputs/eviction_attention.json")
    parser.add_argument("--output", default="scoring/scores.json")
    parser.add_argument(
        "--experiments",
        default="attention_reconstruction_50pct,attention_reconstruction_20pct,attention_reconstruction_10pct,attention_reconstruction_5pct",
        help="Comma-separated experiment names to include in paper-level scores.",
    )
    args = parser.parse_args()

    z = load_json(Path(args.zsmerge)).get("experiments", {})
    e = load_json(Path(args.eviction)).get("experiments", {})
    include = {name.strip() for name in args.experiments.split(",") if name.strip()}

    scores: Dict[str, Dict[str, Dict[str, float]]] = {"experiments": {}}
    for exp_name in sorted(set(z) | set(e)):
        if include and exp_name not in include:
            continue
        scores["experiments"][exp_name] = {"results": {}}
        if exp_name in e:
            scores["experiments"][exp_name]["results"]["eviction"] = {
                "relative_error": e[exp_name]["eviction_relative_error"],
                "error_reduction_pct": 0.0,
                "cache_retention_pct": e[exp_name]["cache_retention_pct"],
                "residual_slots": 0.0,
            }
        if exp_name in z:
            metrics = z[exp_name]
            scores["experiments"][exp_name]["results"]["zsmerge"] = {
                "relative_error": metrics["zsmerge_relative_error"],
                "error_reduction_pct": metrics["error_reduction_pct"],
                "cache_retention_pct": metrics["cache_retention_pct"],
                "residual_slots": metrics["residual_slots"],
            }
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(scores, indent=2) + "\n")
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
