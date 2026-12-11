"""The synths this repository knows: each entry joins a parameter spec to the plugin playing it.

Every other module looks a synth up by name. Adding a synth, or a second spec of one, is
adding an entry to :data:`SYNTHS`.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from synth_setter.params import (
    ContinuousParameter,
    DiscreteLiteralParameter,
    NoteDurationParameter,
    ParamSpec,
)

_REPO_ROOT: Final = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class SurgePyMap:
    """Where a spec's parameters sit in the SurgePy engine.

    .. attribute :: version
       Engine build the ids were read from; a render refuses another.
    .. attribute :: parameter_count
       Parameters the engine reports for the base state; a render refuses another count.
    .. attribute :: synth_side_ids
       Engine-side id of each synth parameter, by spec name.
    """

    version: str
    parameter_count: int
    synth_side_ids: Mapping[str, int]


@dataclass(frozen=True)
class Plugin:
    """The CLAP plugin a spec's rows are played on, as that spec addresses it.

    .. attribute :: clap_id
       Id the plugin registers.
    .. attribute :: versions
       Plugin versions an exported bundle accepts.
    .. attribute :: module_sha256
       SHA-256 of the WCLAP ``module.wasm`` the ids were read from.
    .. attribute :: state_path
       Base state file every render and bundle starts from.
    .. attribute :: state_header_bytes
       Bytes of ``state_path`` before the CLAP state.
    .. attribute :: display_names
       The plugin's own name of each synth parameter, by spec name.
    .. attribute :: surgepy
       The same parameters in the SurgePy engine; ``None`` for a plugin SurgePy cannot play.
    """

    clap_id: str
    versions: tuple[str, ...]
    module_sha256: str
    state_path: Path
    state_header_bytes: int
    display_names: Mapping[str, str]
    surgepy: SurgePyMap | None = None


@dataclass(frozen=True)
class Synth:
    """One registry entry.

    .. attribute :: spec
       Row layout the model predicts.
    .. attribute :: plugin
       Plugin that plays the rows; ``None`` for a spec that only trains.
    """

    spec: ParamSpec
    plugin: Plugin | None = None

    def require_plugin(self, name: str) -> Plugin:
        """Return the plugin, for a caller that renders or exports.

        :param name: Registered name, for the message.
        :returns: The plugin.
        :raises ValueError: The entry declares no plugin.
        """
        if self.plugin is None:
            raise ValueError(f"param_spec {name!r} declares no plugin")
        return self.plugin


# SHA-256 of the pinned Surge XT module.wasm; `make wclap-module` reads this line.
SURGE_XT_WCLAP_SHA256: Final = "1478715fcd43cf741652b795a7309534e08c9d7c37cae782b544a5c513d9dca0"

# CLAP id of each synth parameter, as the Surge XT WCLAP reports it for the baseline patch.
SURGE_SIMPLE_CLAP_IDS: dict[str, int] = {
    "a_amp_eg_attack": 2005836581,
    "a_amp_eg_decay": 3946337085,
    "a_amp_eg_release": 3817344714,
    "a_amp_eg_sustain": 874858726,
    "a_filter_1_cutoff": 4092842705,
    "a_filter_1_feg_mod_amount": 4143694297,
    "a_filter_1_resonance": 8095466,
    "a_filter_2_cutoff": 1540685744,
    "a_filter_2_feg_mod_amount": 1591537336,
    "a_filter_2_resonance": 2506111403,
    "a_filter_eg_attack": 3748646916,
    "a_filter_eg_decay": 538873470,
    "a_filter_eg_release": 2009890251,
    "a_filter_eg_sustain": 3362371559,
    "a_highpass": 3160484876,
    "a_noise_volume": 3102230465,
    "a_osc_1_pitch": 2791424113,
    "a_osc_1_sawtooth": 627352114,
    "a_osc_1_width": 627352117,
    "a_osc_1_sync": 627352118,
    "a_osc_1_volume": 371918427,
    "a_osc_1_pulse": 627352115,
    "a_osc_1_triangle": 627352116,
    "a_osc_2_pitch": 3678927794,
    "a_osc_2_sawtooth": 2370162449,
    "a_osc_2_width": 2370162452,
    "a_osc_2_sync": 2370162453,
    "a_osc_2_volume": 371918428,
    "a_osc_2_pulse": 2370162450,
    "a_osc_2_triangle": 2370162451,
    "a_osc_3_pitch": 271464179,
    "a_osc_3_sawtooth": 4112972784,
    "a_osc_3_width": 4112972787,
    "a_osc_3_sync": 4112972788,
    "a_osc_3_volume": 371918429,
    "a_osc_3_pulse": 4112972785,
    "a_osc_3_triangle": 4112972786,
    "a_lfo_1_amplitude": 2456464138,
    "a_lfo_1_attack": 1908656014,
    "a_lfo_1_decay": 3943202228,
    "a_lfo_1_deform": 1980287499,
    "a_lfo_1_hold": 1235707781,
    "a_lfo_1_phase": 3954372469,
    "a_lfo_1_rate": 1235992486,
    "a_lfo_1_release": 804747137,
    "a_lfo_1_sustain": 2157228445,
    "a_lfo_2_amplitude": 659512779,
    "a_lfo_2_attack": 3651466349,
    "a_lfo_2_decay": 535738613,
    "a_lfo_2_deform": 3723097834,
    "a_lfo_2_hold": 1264336932,
    "a_lfo_2_phase": 546908854,
    "a_lfo_2_rate": 1264621637,
    "a_lfo_2_release": 3292259970,
    "a_lfo_2_sustain": 349773982,
    "a_lfo_3_amplitude": 3157528716,
    "a_lfo_3_attack": 1099309388,
    "a_lfo_3_decay": 1423242294,
    "a_lfo_3_deform": 1170940873,
    "a_lfo_3_hold": 1292966083,
    "a_lfo_3_phase": 1434412535,
    "a_lfo_3_rate": 1293250788,
    "a_lfo_3_release": 1484805507,
    "a_lfo_3_sustain": 2837286815,
    "a_lfo_4_amplitude": 1360577357,
    "a_lfo_4_attack": 2842119723,
    "a_lfo_4_decay": 2310745975,
    "a_lfo_4_deform": 2913751208,
    "a_lfo_4_hold": 1321595234,
    "a_lfo_4_phase": 2321916216,
    "a_lfo_4_rate": 1321879939,
    "a_lfo_4_release": 3972318340,
    "a_lfo_4_sustain": 1029832352,
    "a_lfo_5_amplitude": 3858593294,
    "a_lfo_5_attack": 289962762,
    "a_lfo_5_decay": 3198249656,
    "a_lfo_5_deform": 361594247,
    "a_lfo_5_hold": 1350224385,
    "a_lfo_5_phase": 3209419897,
    "a_lfo_5_rate": 1350509090,
    "a_lfo_5_release": 2164863877,
    "a_lfo_5_sustain": 3517345185,
    "a_lfo_6_amplitude": 2061641935,
    "a_lfo_6_attack": 2032773097,
    "a_lfo_6_decay": 4085753337,
    "a_lfo_6_deform": 2104404582,
    "a_lfo_6_hold": 1378853536,
    "a_lfo_6_release": 357409414,
    "a_lfo_6_sustain": 1709890722,
}

SURGE_SIMPLE_PARAM_SPEC = ParamSpec(
    [
        ContinuousParameter(name="a_amp_eg_attack", min=0.0, max=0.77),  # max around 4s
        ContinuousParameter(name="a_amp_eg_decay", min=0.0, max=0.77),  # max around 4s
        ContinuousParameter(name="a_amp_eg_release", min=0.0, max=0.77),  # max around 4s
        ContinuousParameter(name="a_amp_eg_sustain", min=0.0, max=1.0),
        ContinuousParameter(name="a_filter_1_cutoff", min=0.0, max=1.0),
        ContinuousParameter(name="a_filter_1_feg_mod_amount", min=0.0, max=1.0),
        ContinuousParameter(name="a_filter_1_resonance", min=0.0, max=1.0),
        ContinuousParameter(name="a_filter_2_cutoff", min=0.0, max=1.0),
        ContinuousParameter(name="a_filter_2_feg_mod_amount", min=0.0, max=1.0),
        ContinuousParameter(name="a_filter_2_resonance", min=0.0, max=1.0),
        ContinuousParameter(name="a_filter_eg_attack", min=0.0, max=0.77),  # max around 4s
        ContinuousParameter(name="a_filter_eg_decay", min=0.0, max=0.77),  # max around 4s
        ContinuousParameter(name="a_filter_eg_release", min=0.0, max=0.77),  # max around 4s
        ContinuousParameter(name="a_filter_eg_sustain", min=0.0, max=1.0),
        ContinuousParameter(name="a_highpass", min=0.0, max=1.0, constant_val_p=0.5),
        ContinuousParameter(name="a_noise_volume", min=0.0, max=1.0, constant_val_p=0.67),
        ContinuousParameter(
            name="a_osc_1_pitch", min=0.0, max=1.0, constant_val_p=0.5, constant_val=0.5
        ),
        ContinuousParameter(name="a_osc_1_sawtooth", min=0.0, max=1.0),
        ContinuousParameter(name="a_osc_1_width", min=0.0, max=1.0),
        ContinuousParameter(name="a_osc_1_sync", min=0.0, max=1.0),
        ContinuousParameter(name="a_osc_1_volume", min=0.0, max=1.0),
        ContinuousParameter(name="a_osc_1_pulse", min=0.0, max=1.0),
        ContinuousParameter(name="a_osc_1_triangle", min=0.0, max=1.0),
        ContinuousParameter(
            name="a_osc_2_pitch", min=0.0, max=1.0, constant_val_p=0.5, constant_val=0.5
        ),
        ContinuousParameter(name="a_osc_2_sawtooth", min=0.0, max=1.0),
        ContinuousParameter(name="a_osc_2_width", min=0.0, max=1.0),
        ContinuousParameter(name="a_osc_2_sync", min=0.0, max=1.0),
        ContinuousParameter(name="a_osc_2_volume", min=0.0, max=1.0),
        ContinuousParameter(name="a_osc_2_pulse", min=0.0, max=1.0),
        ContinuousParameter(name="a_osc_2_triangle", min=0.0, max=1.0),
        ContinuousParameter(
            name="a_osc_3_pitch", min=0.0, max=1.0, constant_val_p=0.5, constant_val=0.5
        ),
        ContinuousParameter(name="a_osc_3_sawtooth", min=0.0, max=1.0),
        ContinuousParameter(name="a_osc_3_width", min=0.0, max=1.0),
        ContinuousParameter(name="a_osc_3_sync", min=0.0, max=1.0),
        ContinuousParameter(name="a_osc_3_volume", min=0.0, max=1.0),
        ContinuousParameter(name="a_osc_3_pulse", min=0.0, max=1.0),
        ContinuousParameter(name="a_osc_3_triangle", min=0.0, max=1.0),
        ContinuousParameter(name="a_lfo_1_amplitude", min=0.0, max=1.0, constant_val_p=0.67),
        ContinuousParameter(name="a_lfo_1_attack", min=0.0, max=0.77),
        ContinuousParameter(name="a_lfo_1_decay", min=0.0, max=0.77),
        ContinuousParameter(name="a_lfo_1_deform", min=0.0, max=1.0),
        ContinuousParameter(name="a_lfo_1_hold", min=0.0, max=0.77),
        ContinuousParameter(name="a_lfo_1_phase", min=0.0, max=1.0),
        ContinuousParameter(name="a_lfo_1_rate", min=0.0, max=1.0),
        ContinuousParameter(name="a_lfo_1_release", min=0.0, max=0.77),
        ContinuousParameter(name="a_lfo_1_sustain", min=0.0, max=1.0),
        ContinuousParameter(name="a_lfo_2_amplitude", min=0.0, max=1.0, constant_val_p=0.67),
        ContinuousParameter(name="a_lfo_2_attack", min=0.0, max=0.77),
        ContinuousParameter(name="a_lfo_2_decay", min=0.0, max=0.77),
        ContinuousParameter(name="a_lfo_2_deform", min=0.0, max=1.0),
        ContinuousParameter(name="a_lfo_2_hold", min=0.0, max=0.77),
        ContinuousParameter(name="a_lfo_2_phase", min=0.0, max=1.0),
        ContinuousParameter(name="a_lfo_2_rate", min=0.0, max=1.0),
        ContinuousParameter(name="a_lfo_2_release", min=0.0, max=0.77),
        ContinuousParameter(name="a_lfo_2_sustain", min=0.0, max=1.0),
        ContinuousParameter(name="a_lfo_3_amplitude", min=0.0, max=1.0, constant_val_p=0.67),
        ContinuousParameter(name="a_lfo_3_attack", min=0.0, max=0.77),
        ContinuousParameter(name="a_lfo_3_decay", min=0.0, max=0.77),
        ContinuousParameter(name="a_lfo_3_deform", min=0.0, max=1.0),
        ContinuousParameter(name="a_lfo_3_hold", min=0.0, max=0.77),
        ContinuousParameter(name="a_lfo_3_phase", min=0.0, max=1.0),
        ContinuousParameter(name="a_lfo_3_rate", min=0.0, max=1.0),
        ContinuousParameter(name="a_lfo_3_release", min=0.0, max=0.77),
        ContinuousParameter(name="a_lfo_3_sustain", min=0.0, max=1.0),
        ContinuousParameter(name="a_lfo_4_amplitude", min=0.0, max=1.0, constant_val_p=0.67),
        ContinuousParameter(name="a_lfo_4_attack", min=0.0, max=0.77),
        ContinuousParameter(name="a_lfo_4_decay", min=0.0, max=0.77),
        ContinuousParameter(name="a_lfo_4_deform", min=0.0, max=1.0),
        ContinuousParameter(name="a_lfo_4_hold", min=0.0, max=0.77),
        ContinuousParameter(name="a_lfo_4_phase", min=0.0, max=1.0),
        ContinuousParameter(name="a_lfo_4_rate", min=0.0, max=1.0),
        ContinuousParameter(name="a_lfo_4_release", min=0.0, max=0.77),
        ContinuousParameter(name="a_lfo_4_sustain", min=0.0, max=1.0),
        ContinuousParameter(name="a_lfo_5_amplitude", min=0.0, max=1.0, constant_val_p=0.67),
        ContinuousParameter(name="a_lfo_5_attack", min=0.0, max=0.77),
        ContinuousParameter(name="a_lfo_5_decay", min=0.0, max=0.77),
        ContinuousParameter(name="a_lfo_5_deform", min=0.0, max=1.0),
        ContinuousParameter(name="a_lfo_5_hold", min=0.0, max=0.77),
        ContinuousParameter(name="a_lfo_5_phase", min=0.0, max=1.0),
        ContinuousParameter(name="a_lfo_5_rate", min=0.0, max=1.0),
        ContinuousParameter(name="a_lfo_5_release", min=0.0, max=0.77),
        ContinuousParameter(name="a_lfo_5_sustain", min=0.0, max=1.0),
        ContinuousParameter(name="a_lfo_6_amplitude", min=0.0, max=1.0, constant_val_p=0.67),
        ContinuousParameter(name="a_lfo_6_attack", min=0.0, max=0.77),
        ContinuousParameter(name="a_lfo_6_decay", min=0.0, max=0.77),
        ContinuousParameter(name="a_lfo_6_deform", min=0.0, max=1.0),
        ContinuousParameter(name="a_lfo_6_hold", min=0.0, max=0.77),
        ContinuousParameter(name="a_lfo_6_release", min=0.0, max=0.77),
        ContinuousParameter(name="a_lfo_6_sustain", min=0.0, max=1.0),
    ],
    [
        DiscreteLiteralParameter(
            name="pitch",
            min=48,
            max=72,
        ),
        NoteDurationParameter(name="note_start_and_end", max_note_duration_seconds=4.0),
    ],
    clap_ids=SURGE_SIMPLE_CLAP_IDS,
    velocity=100,
)

# Spec parameter name -> (SurgePy synth-side id, Surge display name) in the baseline patch.
_SURGE_SIMPLE_PARAMETERS: dict[str, tuple[int, str]] = {
    "a_amp_eg_attack": (320, "A Amp EG Attack"),
    "a_amp_eg_decay": (322, "A Amp EG Decay"),
    "a_amp_eg_release": (325, "A Amp EG Release"),
    "a_amp_eg_sustain": (324, "A Amp EG Sustain"),
    "a_filter_1_cutoff": (308, "A Filter 1 Cutoff"),
    "a_filter_1_feg_mod_amount": (310, "A Filter 1 FEG Mod Amount"),
    "a_filter_1_resonance": (309, "A Filter 1 Resonance"),
    "a_filter_2_cutoff": (314, "A Filter 2 Cutoff"),
    "a_filter_2_feg_mod_amount": (318, "A Filter 2 FEG Mod Amount"),
    "a_filter_2_resonance": (316, "A Filter 2 Resonance"),
    "a_filter_eg_attack": (328, "A Filter EG Attack"),
    "a_filter_eg_decay": (330, "A Filter EG Decay"),
    "a_filter_eg_release": (333, "A Filter EG Release"),
    "a_filter_eg_sustain": (332, "A Filter EG Sustain"),
    "a_highpass": (303, "A Highpass"),
    "a_noise_volume": (291, "A Noise Volume"),
    "a_osc_1_pitch": (224, "A Osc 1 Pitch"),
    "a_osc_1_sawtooth": (225, "A Osc 1 Sawtooth"),
    "a_osc_1_width": (228, "A Osc 1 Width"),
    "a_osc_1_sync": (229, "A Osc 1 Sync"),
    "a_osc_1_volume": (271, "A Osc 1 Volume"),
    "a_osc_1_pulse": (226, "A Osc 1 Pulse"),
    "a_osc_1_triangle": (227, "A Osc 1 Triangle"),
    "a_osc_2_pitch": (236, "A Osc 2 Pitch"),
    "a_osc_2_sawtooth": (237, "A Osc 2 Sawtooth"),
    "a_osc_2_width": (240, "A Osc 2 Width"),
    "a_osc_2_sync": (241, "A Osc 2 Sync"),
    "a_osc_2_volume": (275, "A Osc 2 Volume"),
    "a_osc_2_pulse": (238, "A Osc 2 Pulse"),
    "a_osc_2_triangle": (239, "A Osc 2 Triangle"),
    "a_osc_3_pitch": (248, "A Osc 3 Pitch"),
    "a_osc_3_sawtooth": (249, "A Osc 3 Sawtooth"),
    "a_osc_3_width": (252, "A Osc 3 Width"),
    "a_osc_3_sync": (253, "A Osc 3 Sync"),
    "a_osc_3_volume": (279, "A Osc 3 Volume"),
    "a_osc_3_pulse": (250, "A Osc 3 Pulse"),
    "a_osc_3_triangle": (251, "A Osc 3 Triangle"),
    "a_lfo_1_amplitude": (339, "A LFO 1 Amplitude"),
    "a_lfo_1_attack": (344, "A LFO 1 Attack"),
    "a_lfo_1_decay": (346, "A LFO 1 Decay"),
    "a_lfo_1_deform": (340, "A LFO 1 Deform"),
    "a_lfo_1_hold": (345, "A LFO 1 Hold"),
    "a_lfo_1_phase": (338, "A LFO 1 Phase"),
    "a_lfo_1_rate": (337, "A LFO 1 Rate"),
    "a_lfo_1_release": (348, "A LFO 1 Release"),
    "a_lfo_1_sustain": (347, "A LFO 1 Sustain"),
    "a_lfo_2_amplitude": (352, "A LFO 2 Amplitude"),
    "a_lfo_2_attack": (357, "A LFO 2 Attack"),
    "a_lfo_2_decay": (359, "A LFO 2 Decay"),
    "a_lfo_2_deform": (353, "A LFO 2 Deform"),
    "a_lfo_2_hold": (358, "A LFO 2 Hold"),
    "a_lfo_2_phase": (351, "A LFO 2 Phase"),
    "a_lfo_2_rate": (350, "A LFO 2 Rate"),
    "a_lfo_2_release": (361, "A LFO 2 Release"),
    "a_lfo_2_sustain": (360, "A LFO 2 Sustain"),
    "a_lfo_3_amplitude": (365, "A LFO 3 Amplitude"),
    "a_lfo_3_attack": (370, "A LFO 3 Attack"),
    "a_lfo_3_decay": (372, "A LFO 3 Decay"),
    "a_lfo_3_deform": (366, "A LFO 3 Deform"),
    "a_lfo_3_hold": (371, "A LFO 3 Hold"),
    "a_lfo_3_phase": (364, "A LFO 3 Phase"),
    "a_lfo_3_rate": (363, "A LFO 3 Rate"),
    "a_lfo_3_release": (374, "A LFO 3 Release"),
    "a_lfo_3_sustain": (373, "A LFO 3 Sustain"),
    "a_lfo_4_amplitude": (378, "A LFO 4 Amplitude"),
    "a_lfo_4_attack": (383, "A LFO 4 Attack"),
    "a_lfo_4_decay": (385, "A LFO 4 Decay"),
    "a_lfo_4_deform": (379, "A LFO 4 Deform"),
    "a_lfo_4_hold": (384, "A LFO 4 Hold"),
    "a_lfo_4_phase": (377, "A LFO 4 Phase"),
    "a_lfo_4_rate": (376, "A LFO 4 Rate"),
    "a_lfo_4_release": (387, "A LFO 4 Release"),
    "a_lfo_4_sustain": (386, "A LFO 4 Sustain"),
    "a_lfo_5_amplitude": (391, "A LFO 5 Amplitude"),
    "a_lfo_5_attack": (396, "A LFO 5 Attack"),
    "a_lfo_5_decay": (398, "A LFO 5 Decay"),
    "a_lfo_5_deform": (392, "A LFO 5 Deform"),
    "a_lfo_5_hold": (397, "A LFO 5 Hold"),
    "a_lfo_5_phase": (390, "A LFO 5 Phase"),
    "a_lfo_5_rate": (389, "A LFO 5 Rate"),
    "a_lfo_5_release": (400, "A LFO 5 Release"),
    "a_lfo_5_sustain": (399, "A LFO 5 Sustain"),
    "a_lfo_6_amplitude": (404, "A LFO 6 Amplitude"),
    "a_lfo_6_attack": (409, "A LFO 6 Attack"),
    "a_lfo_6_decay": (411, "A LFO 6 Decay"),
    "a_lfo_6_deform": (405, "A LFO 6 Deform"),
    "a_lfo_6_hold": (410, "A LFO 6 Hold"),
    "a_lfo_6_release": (413, "A LFO 6 Release"),
    "a_lfo_6_sustain": (412, "A LFO 6 Sustain"),
}

SYNTHS: dict[str, Synth] = {
    "surge_simple": Synth(
        spec=SURGE_SIMPLE_PARAM_SPEC,
        plugin=Plugin(
            clap_id="com.tinaudio.surge-xt-134",
            versions=("1.3.4",),
            module_sha256=SURGE_XT_WCLAP_SHA256,
            state_path=_REPO_ROOT / "presets" / "surge-simple.fxp",
            # A .fxp is a 60-byte header, then the chunk the plugin loads as CLAP state.
            state_header_bytes=60,
            display_names={
                name: display for name, (_, display) in _SURGE_SIMPLE_PARAMETERS.items()
            },
            surgepy=SurgePyMap(
                version="1.3.master.f7b97c68",
                parameter_count=762,
                synth_side_ids={
                    name: ident for name, (ident, _) in _SURGE_SIMPLE_PARAMETERS.items()
                },
            ),
        ),
    )
}
# Spec of a checkpoint saved before checkpoints recorded one.
UNRECORDED_PARAM_SPEC: Final = "surge_simple"


def resolve_synth(name: str) -> Synth:
    """Look up a synth by name.

    :param name: Key of :data:`SYNTHS`.
    :returns: The registered entry.
    :raises ValueError: No synth is registered under ``name``.
    """
    if name not in SYNTHS:
        raise ValueError(f"unknown param_spec {name!r}; registered: {sorted(SYNTHS)}")
    return SYNTHS[name]


def resolve_param_spec(name: str) -> ParamSpec:
    """Look up a parameter spec by name; an unregistered name fails as in :func:`resolve_synth`.

    :param name: Key of :data:`SYNTHS`.
    :returns: The registered spec.
    """
    return resolve_synth(name).spec
