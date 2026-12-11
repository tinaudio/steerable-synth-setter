# --no-sync: a bare `uv run` re-syncs without the cpu/cu128 extra and swaps the torch build.
help:  ## Show help
	@grep -E '^[.a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "\033[36m%-15s\033[0m %s\n", $$1, $$2}'

format: ## Run every pre-commit hook on all files
	uv run --no-sync pre-commit run -a

test: ## End-to-end tests that run on CPU (rendering tests skip without their engine)
	uv run --no-sync pytest -m "not gpu"

test-gpu: ## The compiled-path regression test; needs a CUDA GPU
	uv run --no-sync pytest -m gpu

# The golden bundle's module.wasm: from WCLAP_ARCHIVE (surge-xt-1.3.4.wclap.tgz) when given,
# else from this repository's release. The digest is the one render_wclap.py pins.
WCLAP_RELEASE := wclap-module-v1
WCLAP_MODULE_SHA256 := $(shell sed -n 's/^WCLAP_MODULE_SHA256: Final = "\(.*\)"$$/\1/p' src/synth_setter/render_wclap.py)
wclap-module: ## Write wclap/module.wasm, the module render.backend=wclap runs
	mkdir -p wclap
	if [ -n "$(WCLAP_ARCHIVE)" ]; then \
		tar -xzOf "$(WCLAP_ARCHIVE)" surge-xt.wclap/module.wasm > wclap/module.wasm; \
	else \
		gh release download $(WCLAP_RELEASE) --pattern module.wasm --dir wclap --clobber; \
	fi
	echo "$(WCLAP_MODULE_SHA256)  wclap/module.wasm" | sha256sum --check

wclap-module-build: ## Rebuild module.wasm from pinned sources, twice, and compare with the pin: OPENDAW=<path>
	scripts/build_wclap_module.sh "$(OPENDAW)"

wclap-bridge: ## Build third_party/opendaw/opendaw-bridge.mjs, the openDAW bridge render.backend=wclap loads
	cd third_party/opendaw && npm ci --ignore-scripts && node build.mjs

.PHONY: help format test test-gpu wclap-module wclap-module-build wclap-bridge
