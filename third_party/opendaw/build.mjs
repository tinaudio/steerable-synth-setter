// Build opendaw-bridge.mjs, the module render.backend=wclap loads, from the openDAW sources in src/:
// `make wclap-bridge`, or `npm ci && node build.mjs` in this directory. The output is not committed.
import {dirname, resolve} from "node:path"
import {fileURLToPath} from "node:url"
import {build} from "esbuild"

// BridgeRender imports the bridge from core-wasm's dist, which is tsc's output of the vendored source
const distToSource = {
    name: "dist-to-source",
    setup: ({onResolve}) => onResolve({filter: /core-wasm\/dist\/wclap\/wclap-bridge$/}, ({path, resolveDir}) =>
        ({path: resolve(resolveDir, `${path.replace("/dist/", "/src/")}.ts`)}))
}
await build({
    absWorkingDir: dirname(fileURLToPath(import.meta.url)),
    entryPoints: ["entry.ts"],
    outfile: "opendaw-bridge.mjs",
    bundle: true,
    format: "esm",
    platform: "neutral",
    target: "es2022",
    plugins: [distToSource],
    // the openDAW sections are AGPL-3.0-or-later (LICENSE); BridgeRender.ts is licensed as this repository
    banner: {js: "// Built by third_party/opendaw/build.mjs from third_party/opendaw/src; do not edit."}
})
