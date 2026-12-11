"""A second registry entry, shaped unlike ``surge_simple``: narrower, renamed, note group reversed.

It addresses three parameters of the pinned Surge XT module under other names, so both engines can
play its rows.
"""

from dataclasses import replace

from synth_setter.params import (
    ContinuousParameter,
    DiscreteLiteralParameter,
    NoteDurationParameter,
    ParamSpec,
)
from synth_setter.synths import SURGE_SIMPLE_CLAP_IDS, SYNTHS, Synth

TOY = "toy"
TOY_VELOCITY = 80
_BORROWED = {
    "brightness": "a_filter_1_cutoff",
    "bite": "a_filter_1_resonance",
    "tail": "a_amp_eg_release",
}
_SURGE = SYNTHS["surge_simple"].require_plugin("surge_simple")
assert _SURGE.surgepy is not None

TOY_CLAP_IDS = {toy: SURGE_SIMPLE_CLAP_IDS[surge] for toy, surge in _BORROWED.items()}
TOY_PARAM_SPEC = ParamSpec(
    [
        ContinuousParameter(name="brightness", min=0.2, max=0.9),
        ContinuousParameter(name="bite", min=0.0, max=0.6),
        ContinuousParameter(name="tail", min=0.1, max=0.5),
    ],
    [
        NoteDurationParameter(name="note_start_and_end", max_note_duration_seconds=2.5),
        DiscreteLiteralParameter(name="pitch", min=36, max=47),
    ],
    clap_ids=TOY_CLAP_IDS,
    velocity=TOY_VELOCITY,
)
TOY_SYNTH = Synth(
    spec=TOY_PARAM_SPEC,
    plugin=replace(
        _SURGE,
        display_names={toy: _SURGE.display_names[surge] for toy, surge in _BORROWED.items()},
        surgepy=replace(
            _SURGE.surgepy,
            synth_side_ids={
                toy: _SURGE.surgepy.synth_side_ids[surge] for toy, surge in _BORROWED.items()
            },
        ),
    ),
)
