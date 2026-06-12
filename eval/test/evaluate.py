from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Set


DEFAULT_EXPERIMENTS = "attention_reconstruction_50pct,attention_reconstruction_5pct"
DEFAULT_OUTPUT = "scoring/scores_test.json"
SLICE_NAME = "test"


def load_json(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text())


def parse_experiments(value: str) -> Set[str]:
    return {name.strip() for name in value.split(",") if name.strip()}


def clean_method_name(raw: str) -> str:
    name = re.sub(r"[^A-Za-z0-9_.-]+", "_", raw.strip())
    return name.strip("._-") or "method"


def method_name_from_path(path: Path) -> str:
    stem = path.stem
    for suffix in ("_attention", "_outputs", "_output", "_results", "_result"):
        if stem.endswith(suffix):
            stem = stem[: -len(suffix)]
            break
    return clean_method_name(stem)


def load_artifact(path: Path) -> Optional[Dict[str, Any]]:
    data = load_json(path)
    experiments = data.get("experiments")
    if not isinstance(experiments, Mapping):
        return None
    method = clean_method_name(str(data.get("method") or method_name_from_path(path)))
    return {"method": method, "path": str(path), "experiments": experiments}


def ordered_artifact_paths(args: argparse.Namespace) -> List[Path]:
    paths: List[Path] = []
    for raw in (args.eviction, args.zsmerge):
        if raw:
            paths.append(Path(raw))

    artifact_dir = Path(args.artifact_dir)
    if artifact_dir.exists():
        paths.extend(sorted(artifact_dir.glob(args.artifact_glob)))

    seen: Set[Path] = set()
    out: List[Path] = []
    for path in paths:
        resolved = path.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        if path.exists():
            out.append(path)
    return out


def load_artifacts(args: argparse.Namespace) -> Dict[str, Dict[str, Any]]:
    artifacts: Dict[str, Dict[str, Any]] = {}
    for path in ordered_artifact_paths(args):
        artifact = load_artifact(path)
        if artifact is None:
            continue
        artifacts[artifact["method"]] = artifact
    return artifacts


def train_methods(path: Path) -> Set[str]:
    data = load_json(path)
    experiments = data.get("experiments")
    if not isinstance(experiments, Mapping):
        return set()
    methods: Set[str] = set()
    for exp_data in experiments.values():
        if not isinstance(exp_data, Mapping):
            continue
        results = exp_data.get("results")
        if not isinstance(results, Mapping):
            continue
        methods.update(clean_method_name(str(name)) for name in results)
    return methods


def metric_value(metrics: Mapping[str, Any], method: str, suffix: str) -> Optional[float]:
    candidates = [suffix, f"{method}_{suffix}"]
    if method == "eviction":
        candidates.append(f"eviction_{suffix}")
    for key in candidates:
        value = metrics.get(key)
        if isinstance(value, (int, float)):
            return float(value)
    matching = [
        float(value)
        for key, value in metrics.items()
        if key.endswith(f"_{suffix}") and key != f"eviction_{suffix}" and isinstance(value, (int, float))
    ]
    if len(matching) == 1:
        return matching[0]
    return None


def eviction_error_for(exp_name: str, method_metrics: Mapping[str, Any], artifacts: Mapping[str, Dict[str, Any]]) -> Optional[float]:
    embedded = method_metrics.get("eviction_relative_error")
    if isinstance(embedded, (int, float)):
        return float(embedded)
    eviction = artifacts.get("eviction")
    if not eviction:
        return None
    exp_metrics = eviction["experiments"].get(exp_name, {})
    if not isinstance(exp_metrics, Mapping):
        return None
    value = exp_metrics.get("eviction_relative_error") or exp_metrics.get("relative_error")
    return float(value) if isinstance(value, (int, float)) else None


def score_one(
    exp_name: str,
    method: str,
    metrics: Mapping[str, Any],
    artifacts: Mapping[str, Dict[str, Any]],
) -> Dict[str, float]:
    relative_error = metric_value(metrics, method, "relative_error")
    if relative_error is None:
        raise ValueError(f"{method}:{exp_name} is missing a relative_error metric")

    cache_retention = metrics.get("cache_retention_pct")
    if not isinstance(cache_retention, (int, float)):
        raise ValueError(f"{method}:{exp_name} is missing cache_retention_pct")

    residual_slots = metrics.get("residual_slots", 0.0)
    if not isinstance(residual_slots, (int, float)):
        raise ValueError(f"{method}:{exp_name} residual_slots must be numeric")

    if method == "eviction":
        error_reduction = 0.0
    else:
        existing = metrics.get("error_reduction_pct")
        if isinstance(existing, (int, float)):
            error_reduction = float(existing)
        else:
            eviction_error = eviction_error_for(exp_name, metrics, artifacts)
            if eviction_error is None or eviction_error == 0.0:
                raise ValueError(f"{method}:{exp_name} needs eviction_relative_error to compute error_reduction_pct")
            error_reduction = 100.0 * (eviction_error - relative_error) / eviction_error

    return {
        "relative_error": float(relative_error),
        "error_reduction_pct": float(error_reduction),
        "cache_retention_pct": float(cache_retention),
        "residual_slots": float(residual_slots),
    }


def build_scores(args: argparse.Namespace) -> Dict[str, Any]:
    include = parse_experiments(args.experiments)
    artifacts = load_artifacts(args)
    if not artifacts:
        raise SystemExit("No method output artifacts found under outputs/.")

    required_methods = train_methods(Path(args.train_scores))
    if required_methods:
        missing = sorted(required_methods - set(artifacts))
        if missing:
            raise SystemExit(f"Missing test artifacts for methods scored on train: {', '.join(missing)}")
        methods = sorted(required_methods)
    else:
        methods = sorted(artifacts)

    scores: Dict[str, Any] = {"_slice": SLICE_NAME, "experiments": {}}
    for exp_name in sorted(include):
        exp_results: Dict[str, Dict[str, float]] = {}
        for method in methods:
            raw_metrics = artifacts[method]["experiments"].get(exp_name)
            if not isinstance(raw_metrics, Mapping):
                if required_methods:
                    raise SystemExit(f"{method} was scored on train but has no {exp_name} test metrics")
                continue
            exp_results[method] = score_one(exp_name, method, raw_metrics, artifacts)
        if exp_results:
            scores["experiments"][exp_name] = {"results": exp_results}

    if not scores["experiments"]:
        selected = ", ".join(sorted(include))
        raise SystemExit(f"No selected {SLICE_NAME} experiments found in method artifacts: {selected}")
    return scores


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--zsmerge", default="outputs/zsmerge_attention.json")
    parser.add_argument("--eviction", default="outputs/eviction_attention.json")
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    parser.add_argument("--experiments", default=DEFAULT_EXPERIMENTS)
    parser.add_argument("--artifact-dir", default="outputs")
    parser.add_argument("--artifact-glob", default="*.json")
    parser.add_argument("--train-scores", default="scoring/scores_train.json")
    args = parser.parse_args()

    scores = build_scores(args)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(scores, indent=2) + "\n")
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
