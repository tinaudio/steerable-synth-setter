# openDAW's WCLAP bridge

`src/` is an exact copy of eight source files, at their openDAW paths. It is interim: the fork will merge
into this repository as a directory, and that tree replaces it.

- Seven files are upstream [openDAW](https://github.com/andremichelle/openDAW) at commit
  `fc90484e77423376f0895c0faadb895d0baa65a0`, unmodified, **AGPL-3.0-or-later** (`LICENSE`): `WclapBridges`
  (`wclap-bridge.ts`) and the six files it imports.
- `BridgeRender.ts` is `packages/app/studio/src/sound-match/BridgeRender.ts` of the fork,
  `tinaudio/webdaw-sound-match`. It is not part of openDAW and carries this repository's licence.

`make wclap-bridge` bundles them with esbuild into `opendaw-bridge.mjs` (git-ignored), with `@opendaw/lib-std`
from npm at the version the files were written against. `BridgeRender.ts` imports the bridge from openDAW's
`core-wasm/dist`; `build.mjs` resolves that one import to the vendored source it is compiled from.

Do not edit `src/`: change the file where it comes from and copy again.
