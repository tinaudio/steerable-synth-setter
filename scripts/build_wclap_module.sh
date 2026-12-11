#!/usr/bin/env bash
# Rebuild the WCLAP module.wasm from pinned sources, twice, and compare it with the
# digest render_wclap.py pins. The pinned module itself comes from `make wclap-module`.
#
# Usage: scripts/build_wclap_module.sh OPENDAW_CHECKOUT [OUTPUT_DIR]
#
# OPENDAW_CHECKOUT is the openDAW fork, tinaudio/webdaw-sound-match. The build uses the
# sound-match/surge-xt-webclap directory whose git tree id is WCLAP_BUILD_INPUTS_TREE
# (render_wclap.py): the checkout's history must hold that tree, at any commit.
#
# Env: EMSDK (installed emsdk of the pinned version; default ~/emsdk),
#      WORK  (scratch directory, must not exist; default /tmp/wclap-module-build),
#      JOBS  (parallel compile jobs; default 8).
# The module embeds an absolute source path, so its bytes depend on WORK.
#
# Writes OUTPUT_DIR (default wclap-build/). Exits 0 on MATCH, 1 on MISMATCH, 2 when it
# refuses.
set -euo pipefail

if (( $# < 1 || $# > 2 )); then
  echo "usage: $0 OPENDAW_CHECKOUT [OUTPUT_DIR]" >&2
  exit 2
fi

REPO="$(cd "$(dirname "$0")/.." && pwd)"
readonly REPO
readonly OPENDAW="$1"
readonly OUTPUT="${2:-${REPO}/wclap-build}"
readonly EMSDK_DIR="${EMSDK:-${HOME}/emsdk}"
readonly WORK_DIR="${WORK:-/tmp/wclap-module-build}"
readonly JOBS="${JOBS:-8}"
readonly INPUTS="sound-match/surge-xt-webclap"
readonly BUILT="build/open-webclap/build/surge-xt-134/web/surge-xt.wclap"

refuse() {
  echo "REFUSED: $*" >&2
  exit 2
}

sha256_of() {
  sha256sum "$1" | cut -d' ' -f1
}

pinned_sha="$(sed -n 's/^SURGE_XT_WCLAP_SHA256: Final = "\(.*\)"$/\1/p' \
  "${REPO}/src/synth_setter/synths.py")"
readonly pinned_sha
inputs_tree="$(sed -n 's/^WCLAP_BUILD_INPUTS_TREE: Final = "\(.*\)"$/\1/p' \
  "${REPO}/src/synth_setter/render_wclap.py")"
readonly inputs_tree
[[ -n "${pinned_sha}" && -n "${inputs_tree}" ]] || refuse "could not read the pins"

git -C "${OPENDAW}" cat-file -e "${inputs_tree}^{tree}" 2> /dev/null \
  || refuse "${OPENDAW} does not have the ${INPUTS} tree ${inputs_tree}"
[[ ! -e "${WORK_DIR}" ]] || refuse "${WORK_DIR} exists: the build needs a clean scratch directory"

mkdir -p "${WORK_DIR}/inputs" "${OUTPUT}"
git -C "${OPENDAW}" archive --prefix="${INPUTS}/" "${inputs_tree}" \
  | tar -x -C "${WORK_DIR}/inputs"
readonly BUILD_SH="${WORK_DIR}/inputs/${INPUTS}/build.sh"

emsdk_wanted="$(sed -n 's/^EMSDK_VERSION=\([0-9.]*\).*/\1/p' "${BUILD_SH}")"
readonly emsdk_wanted
emsdk_found="$(tr -d '"\n' < "${EMSDK_DIR}/upstream/emscripten/emscripten-version.txt" \
  2> /dev/null || true)"
readonly emsdk_found
[[ "${emsdk_found}" == "${emsdk_wanted}" ]] \
  || refuse "${EMSDK_DIR} holds emsdk '${emsdk_found}', the build pins ${emsdk_wanted}"

# The second build recompiles from an empty build directory.
for attempt in 1 2; do
  rm -rf "${WORK_DIR}/build/open-webclap/build"
  env WORK="${WORK_DIR}/build" EMSDK="${EMSDK_DIR}" JOBS="${JOBS}" OUT="${WORK_DIR}/bundle" \
    bash "${BUILD_SH}" > "${WORK_DIR}/build-${attempt}.log" 2>&1 \
    || refuse "build ${attempt} failed: see ${WORK_DIR}/build-${attempt}.log"
  cp "${WORK_DIR}/${BUILT}/module.wasm" "${WORK_DIR}/module-${attempt}.wasm"
done

first_sha="$(sha256_of "${WORK_DIR}/module-1.wasm")"
second_sha="$(sha256_of "${WORK_DIR}/module-2.wasm")"
readonly first_sha second_sha
reproducible="no (second build ${second_sha})"
[[ "${first_sha}" != "${second_sha}" ]] || reproducible="yes (two builds, identical bytes)"
verdict="MISMATCH"
[[ "${first_sha}" != "${pinned_sha}" ]] || verdict="MATCH"

cp "${WORK_DIR}/module-1.wasm" "${OUTPUT}/module.wasm"
cp -R "${WORK_DIR}/${BUILT}/LICENSE" "${WORK_DIR}/${BUILT}/NOTICES.md" \
  "${WORK_DIR}/${BUILT}/licenses" "${OUTPUT}/"
{
  echo "module.wasm: Surge XT 1.3.4 as a WCLAP module"
  echo "sha256:            ${first_sha}"
  echo "bytes:             $(stat -c %s "${OUTPUT}/module.wasm")"
  echo "pinned sha256:     ${pinned_sha} (${verdict})"
  echo "bit-reproducible:  ${reproducible}"
  echo "built:             $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "build path:        ${WORK_DIR}/build (embedded in the module)"
  echo "emsdk:             ${emsdk_found}"
  echo "build inputs:      ${INPUTS} of the openDAW fork, git tree ${inputs_tree}"
  echo "source pins (from its build.sh):"
  sed -n 's/^\([A-Z_]*_\(COMMIT\|TAG\|TGZ\)\)=\(.*\)$/  \1=\3/p' "${BUILD_SH}"
  echo "built by:          scripts/build_wclap_module.sh at $(git -C "${REPO}" rev-parse HEAD)"
} > "${OUTPUT}/PROVENANCE.txt"

cat "${OUTPUT}/PROVENANCE.txt"
echo
echo "================ ${verdict}: built ${first_sha}, pinned ${pinned_sha} ================"
[[ "${verdict}" == "MATCH" ]]
