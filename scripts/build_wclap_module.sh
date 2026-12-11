#!/usr/bin/env bash
# Rebuild the Surge XT 1.3.4 WCLAP module.wasm from pinned sources, twice, and compare
# it with the digest render_wclap.py pins.
#
# This is the documented way to rebuild, not how the pinned module is obtained (that is
# `make wclap-module`, from the release). The result is byte-different from the pinned
# module and behaves the same: it differs in one embedded build path. Pinning a rebuilt
# module instead means re-running the parity suite (tests/test_render_wclap.py).
#
# Usage: scripts/build_wclap_module.sh OPENDAW_CHECKOUT [OUTPUT_DIR]
#
# The build inputs (build.sh, port/, patches/) are sound-match/surge-xt-webclap of the
# openDAW fork at the commit render_wclap.py names (OPENDAW_FORK_COMMIT); that build.sh
# pins Surge, open-webclap, JUCE and the emsdk version. They are taken with
# `git archive`, so nothing uncommitted can enter the build.
#
# Env: EMSDK (an installed emsdk of the version build.sh names; default ~/emsdk),
#      WORK  (scratch directory, must not exist; default /tmp/wclap-module-build),
#      JOBS  (parallel compile jobs; default 8).
# The module embeds one absolute source path, so its bytes depend on WORK: two builds
# at one WORK are identical, and builds at two WORK paths of equal length differ in
# that path alone.
#
# Writes OUTPUT_DIR (default wclap-build/): module.wasm, its LICENSE, NOTICES.md and
# licenses/, and PROVENANCE.txt. Exits 0 on MATCH, 1 on MISMATCH, 2 when it refuses.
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

pinned_sha="$(sed -n 's/^WCLAP_MODULE_SHA256: Final = "\(.*\)"$/\1/p' \
  "${REPO}/src/synth_setter/render_wclap.py")"
readonly pinned_sha
fork_commit="$(sed -n 's/^OPENDAW_FORK_COMMIT: Final = "\(.*\)"$/\1/p' \
  "${REPO}/src/synth_setter/render_wclap.py")"
readonly fork_commit
[[ -n "${pinned_sha}" && -n "${fork_commit}" ]] || refuse "could not read the pins"

git -C "${OPENDAW}" cat-file -e "${fork_commit}^{commit}" 2> /dev/null \
  || refuse "${OPENDAW} does not have commit ${fork_commit}"
[[ -z "$(git -C "${OPENDAW}" status --porcelain -- "${INPUTS}")" ]] \
  || refuse "${OPENDAW}/${INPUTS} has uncommitted changes"
[[ ! -e "${WORK_DIR}" ]] || refuse "${WORK_DIR} exists: the build needs a clean scratch directory"

mkdir -p "${WORK_DIR}/inputs" "${OUTPUT}"
git -C "${OPENDAW}" archive "${fork_commit}" "${INPUTS}" | tar -x -C "${WORK_DIR}/inputs"
readonly BUILD_SH="${WORK_DIR}/inputs/${INPUTS}/build.sh"

emsdk_wanted="$(sed -n 's/^EMSDK_VERSION=\([0-9.]*\).*/\1/p' "${BUILD_SH}")"
readonly emsdk_wanted
emsdk_found="$(tr -d '"\n' < "${EMSDK_DIR}/upstream/emscripten/emscripten-version.txt" \
  2> /dev/null || true)"
readonly emsdk_found
[[ "${emsdk_found}" == "${emsdk_wanted}" ]] \
  || refuse "${EMSDK_DIR} holds emsdk '${emsdk_found}', the build pins ${emsdk_wanted}"

# Sources are fetched once at build.sh's pins; the second build compiles them again
# from an empty build directory.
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
  echo "build inputs:      ${INPUTS} of the openDAW fork at ${fork_commit}"
  echo "source pins (from its build.sh):"
  sed -n 's/^\([A-Z_]*_\(COMMIT\|TAG\|TGZ\)\)=\(.*\)$/  \1=\3/p' "${BUILD_SH}"
  echo "built by:          scripts/build_wclap_module.sh at $(git -C "${REPO}" rev-parse HEAD)"
} > "${OUTPUT}/PROVENANCE.txt"

cat "${OUTPUT}/PROVENANCE.txt"
echo
echo "================ ${verdict}: built ${first_sha}, pinned ${pinned_sha} ================"
[[ "${verdict}" == "MATCH" ]]
