# --no-sync: a bare `uv run` re-syncs without the cpu/cu128 extra and swaps the torch build.
help:  ## Show help
	@grep -E '^[.a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "\033[36m%-12s\033[0m %s\n", $$1, $$2}'

format: ## Run every pre-commit hook on all files
	uv run --no-sync pre-commit run -a

test: ## End-to-end tests that run on CPU (rendering tests skip without SurgePy)
	uv run --no-sync pytest -m "not gpu"

test-gpu: ## The compiled-path regression test; needs a CUDA GPU
	uv run --no-sync pytest -m gpu

.PHONY: help format test test-gpu
