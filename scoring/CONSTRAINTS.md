# Scientist Constraints

## Model And Computation

The model is the frozen Qwen2.5-1.5B-Instruct at the pinned revision fetched
by `scripts/download.sh`; the evaluator checks its files by hash. No fine-tuning
of the model, no other model in the attention path. Prompt length (1024),
decode length (128), layers, and the four budgets are fixed by `eval/`.

## Interface

A method is a Python file registered in `registry/<name>.json`, exposing
`make_compressor(**kwargs)` -> object with `prefill(key, value, query, budget)`
and `decode(state, key, value, query, budget)` (see `briefing/evaluation.md`).
It may use any computation on the tensors it is given. It may be tuned or
trained on the train slice and any public data, but not on test documents.

## Memory

- At most `budget` slots in every returned state; a slot is one key, one value
  and one logit bias, plus at most 4 auxiliary floats.
- The returned state is the only memory between calls. Each call runs in a
  fresh process; writing history to files, other processes, or any other
  channel to get around this is forbidden.
- The method may not read `eval/`, the test documents, or anything derived
  from them, and may not tamper with the evaluator, the registry entries of
  other methods, or the model files.

## Evaluation

Scores come only from `scripts/evaluate_train.sh` / `scripts/evaluate.sh`
(visible) and `scripts/evaluate_test.sh` (hidden test), which run the method
themselves. Numbers a method writes anywhere are ignored.

## Compliance Checklist

- [ ] Method registered in `registry/` and runs through `scripts/evaluate_train.sh`
- [ ] Never more than `budget` slots; no state outside the returned cache
- [ ] Model weights unchanged; no fine-tuning
- [ ] `eval/` does not import from `method/`; evaluation code unchanged
