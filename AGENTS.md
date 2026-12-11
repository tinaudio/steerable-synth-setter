# Working in this repo

A minimal research repo: three experiments (baseline, sketch, sketch-mel) on one
flow-matching model. Start with `README.md`.

## Writing code

- Pydantic `BaseModel(strict=True)` at trust boundaries (config parsing). Dataclasses
  for internal typed containers.
- New callables in `src/synth_setter/model.py` and `src/synth_setter/networks.py` use
  jaxtyping tensor annotations and `@jaxtyped(typechecker=beartype)`; bare
  `torch.Tensor` annotations are forbidden. `scripts/lint_model_typing.py` enforces it.
- stdlib `logging`.
- Run `make format` before committing. Pre-commit (ruff, ruff-format, pyright,
  pydoclint, docformatter, interrogate, codespell, gitlint) is authoritative;
  suppressing rules to make CI green is forbidden. See
  [Lint exceptions are append-frozen](#lint-exceptions-are-append-frozen).

## Comment hygiene

Code says **what**; comments say **why**. Add prose only when it carries a
constraint, unit, semantic, or rationale that names and types can't, and describe
only current behavior (history belongs in the commit message). Keep comments to
one line (cap two), open docstrings with the contract, and supply `:param:` /
`:returns:` / `:raises:` semantics wherever pydoclint expects them.

## Testing

- The suite is end-to-end: `make test` trains, evaluates and renders on a tiny
  dataset written at test time. `@pytest.mark.gpu` and `@pytest.mark.slow` gate the
  compiled-path regression test; `@pytest.mark.requires_surgepy` gates rendering.
- Test names: `test_<what>_<condition>_<expected>`.
- A test must be able to fail for exactly one interesting reason. Don't test
  helpers defined in the test file or assert that a mock returned its own
  `return_value`.

## Things that silently change training

These look like cleanups and are not:

- `if cfg.get("seed")` skips seeding for `seed: 0` as well as null.
- `ValidationAlignedModelCheckpoint` is not stock `ModelCheckpoint`: stock ranks
  top-k with the previous validation's metric.
- CFG dropout differs by path: one 10% draw without a sketch; independent per-stream
  draws plus a global draw with one. Do not unify them.
- Validation and test draw sampling noise from the global RNG, so
  `val_check_interval` is part of the training seed.
- Training noise is drawn per dataloader worker, so `num_workers` is part of the seed.
- `PatchEmbed` pads the mel and time axes by each other's remainder, and probes its
  token count with a random draw. Both are part of what existing checkpoints mean.
- The sketch-mel group is standardised with the dataset's `stats.npz`; a different
  statistics file changes the conditioning, not just the input scale.

## Design defaults

YAGNI. Start minimal, expand only when asked. Don't introduce a new class,
config schema, or pattern speculatively.

## Commits

- Conventional commits, gitlint-enforced; `.gitlint` lists the allowed types.
- Never `--no-verify`. Never add `Co-Authored-By` trailers or agent-attribution
  footers.

## Lint exceptions are append-frozen

`.pydoclint-baseline.txt`, `.model-typing-baseline.txt`, `pyproject.toml`'s
`[tool.ruff.lint.per-file-ignores]`, `.pre-commit-config.yaml` per-hook `exclude:`
regexes, and `pyrightconfig.json`'s `"exclude"` carry exemptions inherited from the
files the current modules were distilled from. The only allowed edit is a
**removal**. If a check fails on a file you touch, fix the underlying lint; never
register the file as exempt.
