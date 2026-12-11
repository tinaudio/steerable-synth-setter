import {asDefined, EmptyExec, isDefined, Optional, panic, Provider, UUID} from "@opendaw/lib-std"
import {WclapBundle, WclapParamInfo, WclapStatus} from "@opendaw/studio-adapters"
// the package entry point does not export the bridge: its built module, beside the entry point in the package dist
import {WclapBridges, WclapHostCallbacks} from "../../../../studio/core-wasm/dist/wclap/wclap-bridge"

// The Sound Match render stage (sound-match/docs/design/opendaw-integration.md 5.4): the plugin on the track, hosted
// by openDAW's own CLAP host outside the engine. It takes the model's two CLAP event lists as they are, renders the
// clip the model is scored on and saves the plugin's state, which is what the match writes to the new device.
export namespace BridgeRender {
    export type ParameterEvent = { param_id: number, value: number }
    export type NoteEvent = {
        type: number, time: number, key: number, velocity: number, channel: number, port_index: number, note_id: number
    }
    export type NoteConstants = { channel?: number, port_index?: number, note_id?: number }
    export type Events = { parameters: ReadonlyArray<ParameterEvent>, notes: ReadonlyArray<NoteEvent> }
    export type Input = {
        // the bundle's module.wasm, the bytes the device on the track runs
        module: Uint8Array<ArrayBuffer>
        clapId: string
        // the plugin's CLAP state the events are laid over: Surge's `sub3` chunk of the base preset
        baseState: Uint8Array
        events: Events
        sampleRate: number
        frames: number
        // names for the refusal message, by param_id
        names?: ReadonlyMap<number, string>
        // asked between process calls: true ends the render with `Cancelled`
        cancelled?: Provider<boolean>
    }
    export type Output = {
        left: Float32Array
        right: Float32Array
        // the plugin's CLAP state after the events and the render
        state: Uint8Array
        // what the plugin reported when it loaded
        params: ReadonlyArray<WclapParamInfo>
        // the discarded process calls that delivered the parameter events before the clip
        settlingCalls: number
    }

    export class Cancelled extends Error {}

    // clap/events.h
    export const NoteOn = 0
    export const NoteOff = 1
    // crates/abi PARAM_KIND_FLOAT: the value is passed to the plugin as it is
    const ParamKindFloat = 2
    const Quantum = 128
    // the bridge's MAX_PARAM_EVENTS: what one process call delivers, the rest stay queued for the next call
    const ParameterEventsPerCall = 128
    // the bridge's MAX_NOTE_EVENTS: what it queues for one process call, the rest it drops without an error
    const NoteEventsPerCall = 128
    // what the bridge writes into every note event
    const NoteChannel = 0
    const NotePort = 0
    const NoteId = -1
    // the plugin has no tempo to follow: a stopped transport at the bridge's unit-test tempo
    const Bpm = 120
    const Position = 0
    const Stopped = 0
    const Url = "sound-match:module"
    // the bridge's status message when clap.state load returns false
    const RejectedState = "rejected its saved state"
    // offsets in the memory the bridge reads its arguments from and writes the rendered samples to
    const UuidPtr = 0
    const UrlPtr = 16
    const IdPtr = 1024
    const In0 = 2048
    const In1 = In0 + Quantum * 4
    const Out0 = In1 + Quantum * 4
    const Out1 = Out0 + Quantum * 4
    const StatePtr = Out1 + Quantum * 4
    const PageBytes = 65536
    // how often the render yields, so that a `cancel` message can be delivered to the worker
    const YieldEveryChunks = 256

    const nextTask = (): Promise<void> => new Promise(resolve => setTimeout(resolve, 0))

    const numeric = (value: number | void, call: string): number =>
        typeof value === "number" ? value : panic(`${call} returned no number`)

    type Host = {
        params: ReadonlyArray<WclapParamInfo>, status: Array<WclapStatus>, states: Array<Uint8Array>,
        loads: Array<Promise<unknown>>
    }
    type Instance = {
        memory: WebAssembly.Memory, bridges: WclapBridges, imports: ReturnType<WclapBridges["imports"]>,
        host: Host, handle: number, uuid: string, failed: Provider<Optional<string>>
    }

    // Channel, port and note id are fixed by the bridge: a declared constant that differs is refused, not changed
    export const refuseNoteConstants = (declared: NoteConstants, what: string): void => {
        const {channel, port_index, note_id} = declared
        const differs = (isDefined(channel) && channel !== NoteChannel) || (isDefined(port_index) && port_index !== NotePort)
            || (isDefined(note_id) && note_id !== NoteId)
        if (differs) {
            return panic(`${what} has channel ${channel}, port ${port_index}, note id ${note_id}: `
                + `the host delivers channel ${NoteChannel}, port ${NotePort}, note id ${NoteId}`)
        }
    }

    // A plugin instance that came up holding `state`: the state is handed over before the load, so the bridge loads it
    // during instantiation and reads the parameters after it, as it does for a device on a track.
    const open = async (module: Uint8Array<ArrayBuffer>, clapId: string, state: Uint8Array, sampleRate: number): Promise<Instance> => {
        const memory = new WebAssembly.Memory({initial: Math.ceil((StatePtr + state.length) / PageBytes) + 1})
        const host: Host = {params: [], status: [], states: [], loads: []}
        const bundle: WclapBundle = {files: [{path: "module.wasm", bytes: module}]}
        const callbacks: WclapHostCallbacks = {
            loadBundle: () => Promise.resolve(bundle),
            sendGui: EmptyExec,
            sendState: (_uuid, bytes) => {host.states.push(new Uint8Array(bytes))},
            sendParams: (_uuid, params) => {host.params = params.map(param => ({...param}))},
            sendParam: EmptyExec,
            sendHovered: EmptyExec,
            requestGuiResize: EmptyExec,
            requestGuiShow: EmptyExec,
            requestGuiHide: EmptyExec,
            sendStatus: (_uuid, status) => {host.status.push(status)},
            requestSave: EmptyExec,
            track: promise => {host.loads.push(promise)}
        }
        const bridges = new WclapBridges(memory, sampleRate, callbacks)
        const imports = bridges.imports()
        const bytes = new Uint8Array(memory.buffer)
        // the bridge reads 16 raw bytes, the layout of lib-std's UUID.Bytes
        const uuidBytes = UUID.generate()
        bytes.set(uuidBytes, UuidPtr)
        const url = new TextEncoder().encode(Url)
        const id = new TextEncoder().encode(clapId)
        bytes.set(url, UrlPtr)
        bytes.set(id, IdPtr)
        bytes.set(state, StatePtr)
        const failed = (): Optional<string> => host.status.find(status => status.state === "failed")?.message
        const handle = numeric(imports.host_wclap_create(UuidPtr), "host_wclap_create")
        const load = async (): Promise<void> => {
            imports.host_wclap_state_bytes(handle, StatePtr, state.length)
            imports.host_wclap_load(handle, UrlPtr, url.length, IdPtr, id.length)
            await Promise.all(host.loads)
            if (host.status.at(-1)?.state !== "ready") {
                return panic(`the plugin did not load in the worker: ${failed() ?? "no ready status"}`)
            }
            const refusal = host.status.find(status => status.message.endsWith(RejectedState))
            if (isDefined(refusal)) {return panic(refusal.message)}
        }
        await load().catch((error: unknown) => {
            imports.host_wclap_release(handle)
            throw error
        })
        return {memory, bridges, imports, host, handle, uuid: UUID.toString(uuidBytes), failed}
    }

    // What a fresh instance reports for its parameters after it loaded `state`
    export const reportAfterState = async ({module, clapId, state, sampleRate}: {
        module: Uint8Array<ArrayBuffer>, clapId: string, state: Uint8Array, sampleRate: number
    }): Promise<ReadonlyArray<WclapParamInfo>> => {
        const {imports, handle, host} = await open(module, clapId, state, sampleRate)
        imports.host_wclap_release(handle)
        return host.params
    }

    export const render = async (input: Input): Promise<Output> => {
        const {module, clapId, baseState, events, sampleRate, frames} = input
        const {memory, bridges, imports, host, handle, uuid, failed} = await open(module, clapId, baseState, sampleRate)
        const run = async (): Promise<Output> => {
            // the bridge drops an event whose id the plugin did not report, without an error
            const reported = new Set(host.params.map(param => param.id))
            const missing = events.parameters.filter(({param_id}) => !reported.has(param_id))
            if (missing.length > 0) {
                const name = (paramId: number): string => `${input.names?.get(paramId) ?? "?"} (${paramId})`
                throw new Error(`the plugin does not report ${missing.length} of the model's ${events.parameters.length} `
                    + `parameter ids: ${missing.slice(0, 3).map(({param_id}) => name(param_id)).join(", ")}`)
            }
            // the bridge passes a value as it is, and a note's channel, port and note id are its own constants
            const ranges = new Map(host.params.map(param => [param.id, param]))
            for (const {param_id, value} of events.parameters) {
                const {min, max} = asDefined(ranges.get(param_id), "reported parameter")
                if (!(value >= min && value <= max)) {
                    throw new Error(`parameter ${param_id} value ${value} is outside the plugin's declared range [${min}, ${max}]`)
                }
            }
            events.notes.forEach((note, index) => refuseNoteConstants(note, `note event ${index}`))
            const perFrame = new Map<number, number>()
            events.notes.forEach(({time}) => perFrame.set(time, (perFrame.get(time) ?? 0) + 1))
            const crowded = Array.from(perFrame).find(([, count]) => count > NoteEventsPerCall)
            if (isDefined(crowded)) {
                throw new Error(`${crowded[1]} note events fall on frame ${crowded[0]}: `
                    + `the host delivers at most ${NoteEventsPerCall} on one frame`)
            }
            for (const {param_id, value} of events.parameters) {
                imports.host_wclap_param(handle, param_id, ParamKindFloat, value, NaN)
            }
            new Float32Array(memory.buffer, In0, Quantum * 2).fill(0)
            // discarded calls deliver the parameters, 128 a call, so the clip's frame 0 meets a plugin that ran with them all
            const settlingCalls = Math.max(1, Math.ceil(events.parameters.length / ParameterEventsPerCall))
            for (let call = 0; call < settlingCalls; call++) {
                if (imports.host_wclap_process(handle, In0, In1, Out0, Out1, Quantum, Bpm, Position, Stopped) !== 1) {
                    throw new Error(`the plugin failed in settling call ${call + 1}: ${failed() ?? "process returned 0"}`)
                }
            }
            const left = new Float32Array(frames)
            const right = new Float32Array(frames)
            // the bridge writes every event at frame 0 of a process call: a call starts at each note's frame
            const notes = [...events.notes].sort((a, b) => a.time - b.time)
            const state = {frame: 0, note: 0, chunks: 0}
            while (state.frame < frames) {
                if (state.chunks++ % YieldEveryChunks === 0) {
                    await nextTask()
                    if (input.cancelled?.() === true) {throw new Cancelled("cancelled")}
                }
                while (state.note < notes.length && notes[state.note].time <= state.frame) {
                    const {type, key, velocity} = notes[state.note++]
                    imports.host_wclap_note(handle, type === NoteOn ? 1 : 0, key, velocity)
                }
                const until = state.note < notes.length ? Math.min(frames, notes[state.note].time) : frames
                const count = Math.min(Quantum, until - state.frame)
                const ok = imports.host_wclap_process(handle, In0, In1, Out0, Out1, count, Bpm, Position, Stopped)
                if (ok !== 1) {
                    throw new Error(`the plugin failed to render at frame ${state.frame}: ${failed() ?? "process returned 0"}`)
                }
                left.set(new Float32Array(memory.buffer, Out0, count), state.frame)
                right.set(new Float32Array(memory.buffer, Out1, count), state.frame)
                state.frame += count
            }
            // answered inside the call, through sendState. The bridge reports nothing for a state equal to the last it saw
            bridges.saveState(uuid)
            const saved = host.states.at(-1)
            if (!isDefined(saved)) {return panic("the plugin's state was not saved: it equals the state it was loaded with")}
            return {left, right, state: saved, params: host.params, settlingCalls}
        }
        return run().finally(() => imports.host_wclap_release(handle))
    }
}
