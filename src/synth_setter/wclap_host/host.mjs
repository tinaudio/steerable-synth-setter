// The Node side of render.backend=wclap: openDAW's BridgeRender, driven over stdin/stdout by WclapRenderer.
//
//   node host.mjs BUNDLE      BUNDLE is third_party/opendaw/opendaw-bridge.mjs (make wclap-bridge)
//
// A frame is "WCL1", a little-endian u32 header length, a JSON header, then header.payloadBytes raw bytes.
//   hello  -> {op, module, state, clapId, sampleRate, seed}
//          <- {ok, params: [{id, name, min, max}], moduleSha256, node}
//   render -> {op, id, frames, parameters: [{param_id, value}], notes: [BridgeRender.NoteEvent]}
//          <- {ok, id, settlingCalls, rssBytes} + left f32[frames] + right f32[frames]
//          <- {ok: false, id, kind: "refused" | "plugin" | "internal", message}
// This file holds no CLAP logic: every plugin call is BridgeRender's. Licensed as this repository (LICENSE);
// the openDAW bridge in the bundle it imports is AGPL-3.0-or-later (third_party/opendaw/LICENSE).
import {Console} from "node:console"
import {createHash} from "node:crypto"
import {readFileSync} from "node:fs"
import {pathToFileURL} from "node:url"

const MAGIC = Buffer.from("WCL1")
const PREFIX_BYTES = MAGIC.length + 4
// A .fxp is a 60-byte header, then Surge's `sub3` chunk: the CLAP state BridgeRender lays the events over
const FXP_HEADER_BYTES = 60
const CLOCK_EPOCH_MS = 1_700_000_000_000

// The bridge's WASI shim reads crypto.getRandomValues, performance.now and Date.now through globals at call
// time. With a seed, the three answer from this state, which every render resets; seed null restores real ones.
// Surge seeds its oscillator phases from the wall clock's whole seconds, not from random bytes, so the seed
// also moves the wall clock's first instant, one second per seed.
const pin = {seed: null, word: 0, reads: 0}
const real = {crypto: globalThis.crypto, performanceNow: performance.now.bind(performance), dateNow: Date.now}
const reseed = () => {
    pin.word = (pin.seed ?? 0) >>> 0
    pin.reads = 0
}
// mulberry32: a counter stepped by a constant, then mixed
const nextWord = () => {
    pin.word = (pin.word + 0x6D2B79F5) >>> 0
    const mixed = Math.imul(pin.word ^ (pin.word >>> 15), pin.word | 1)
    const again = mixed ^ (mixed + Math.imul(mixed ^ (mixed >>> 7), mixed | 61))
    return (again ^ (again >>> 14)) >>> 0
}
const getRandomValues = target => {
    if (pin.seed === null) {return real.crypto.getRandomValues(target)}
    new Uint8Array(target.buffer, target.byteOffset, target.byteLength).forEach((_, index, bytes) => {
        bytes[index] = nextWord() >>> 24
    })
    return target
}
// one millisecond per read: monotonic, and a plugin waiting on the clock still sees it move
const pinnedClock = (origin, now) => () => pin.seed === null ? now() : origin(pin.seed) + pin.reads++
Object.defineProperty(globalThis, "crypto", {
    value: {getRandomValues, subtle: real.crypto.subtle, randomUUID: () => real.crypto.randomUUID()}
})
Object.defineProperty(globalThis, "performance", {value: {now: pinnedClock(() => 0, real.performanceNow)}})
Date.now = pinnedClock(seed => CLOCK_EPOCH_MS + seed * 1000, real.dateNow)
// the bridge prints the plugin's output with console.log, and stdout carries the frames
globalThis.console = new Console(process.stderr, process.stderr)

const {BridgeRender} = await import(pathToFileURL(process.argv[2]).href)

const send = (header, ...payload) => {
    const payloadBytes = payload.reduce((sum, part) => sum + part.length, 0)
    const json = Buffer.from(JSON.stringify({...header, payloadBytes}))
    const length = Buffer.alloc(4)
    length.writeUInt32LE(json.length)
    process.stdout.write(Buffer.concat([MAGIC, length, json, ...payload]))
}

const session = {}
const hello = async ({module, state, clapId, sampleRate, seed}) => {
    const bytes = new Uint8Array(readFileSync(module))
    // held for the life of the process: V8 keeps the compiled code of a module that is alive, so the
    // instances BridgeRender creates per render do not compile again
    const kept = await WebAssembly.compile(bytes)
    const baseState = new Uint8Array(readFileSync(state)).slice(FXP_HEADER_BYTES)
    Object.assign(session, {module: bytes, kept, baseState, clapId, sampleRate})
    pin.seed = seed
    reseed()
    const params = await BridgeRender.reportAfterState({module: bytes, clapId, state: baseState, sampleRate})
    send({
        ok: true,
        params: params.map(({id, name, min, max}) => ({id, name, min, max})),
        moduleSha256: createHash("sha256").update(bytes).digest("hex"),
        node: process.version
    })
}

const render = async ({id, frames, parameters, notes}) => {
    const {module, baseState, clapId, sampleRate} = session
    reseed()
    const {left, right, settlingCalls} = await BridgeRender.render(
        {module, clapId, baseState, events: {parameters, notes}, sampleRate, frames})
    const samples = channel => Buffer.from(channel.buffer, channel.byteOffset, channel.byteLength)
    send({ok: true, id, settlingCalls, rssBytes: process.memoryUsage().rss}, samples(left), samples(right))
}

// BridgeRender refuses a request with a plain Error before or instead of rendering; a failing plugin says so
const kindOf = error => {
    if (error instanceof WebAssembly.RuntimeError || /^the plugin (failed|did not load)/.test(error?.message)) {
        return "plugin"
    }
    return error?.constructor === Error ? "refused" : "internal"
}

const handle = async request => {
    try {
        await (request.op === "hello" ? hello(request) : render(request))
    } catch (error) {
        send({ok: false, id: request.id, kind: kindOf(error), message: String(error?.message ?? error)})
    }
}

let pending = Buffer.alloc(0)
// stdin closing ends the loop and the process, so a parent that dies leaves no host behind
for await (const chunk of process.stdin) {
    pending = Buffer.concat([pending, chunk])
    while (pending.length >= PREFIX_BYTES) {
        if (!pending.subarray(0, MAGIC.length).equals(MAGIC)) {
            console.error("wclap host: request does not start with WCL1")
            process.exit(2)
        }
        const end = PREFIX_BYTES + pending.readUInt32LE(MAGIC.length)
        if (pending.length < end) {break}
        const request = JSON.parse(pending.subarray(PREFIX_BYTES, end).toString("utf8"))
        pending = pending.subarray(end)
        await handle(request)
    }
}
