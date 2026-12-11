#!/usr/bin/env bash
# Install what LOCAL-QUICKSTART.md needs on a Mac that has nothing: Homebrew, then git, Node,
# uv (which brings Python 3.12) and gh. The studio's own tools are the DAW repository's to install.
#
# Safe to run again: a step whose result is already there is skipped. It logs in to nothing and
# clones nothing. At the end it says whether GitHub access is set; it never prints a value.
#
# Homebrew's installer asks for the password once (sudo) and installs Apple's command line tools.
#
# Usage: scripts/install-macos.sh
set -euo pipefail

if [ "$(uname -s)" != Darwin ]; then
  echo "this script is for macOS; on Linux install git, node, uv and gh yourself" >&2
  exit 2
fi
[ "$(uname -m)" = arm64 ] || echo "note: written for Apple Silicon; this is $(uname -m)"

if ! command -v brew >/dev/null && [ ! -x /opt/homebrew/bin/brew ] && [ ! -x /usr/local/bin/brew ]; then
  NONINTERACTIVE=1 /bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"
fi
for prefix in /opt/homebrew /usr/local; do
  if [ -x "$prefix/bin/brew" ]; then eval "$("$prefix/bin/brew" shellenv)"; break; fi
done

# node builds and runs the WCLAP render host; gh downloads the WCLAP module release asset
for formula in git node uv gh; do
  brew list --formula "$formula" >/dev/null 2>&1 || brew install "$formula"
done
uv python install 3.12

echo
echo "Installed: $(git --version), node $(node --version), $(uv --version), $(gh --version | head -1)"
echo
if gh auth status >/dev/null 2>&1 || [ -n "${GH_TOKEN:-}" ]; then github=set; else github="MISSING: run 'gh auth login' or set GH_TOKEN"; fi
echo "GitHub access to this repository: $github   (make wclap-module, a release asset)"
echo
echo "Open a new terminal, or run:  eval \"\$(brew shellenv)\""
