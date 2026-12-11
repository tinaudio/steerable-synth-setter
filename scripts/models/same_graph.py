"""Compare two ``solve.onnx`` files on the same inputs with onnxruntime on CPU.

Used to show the demo checkpoint's bundle from this tree computes what the released one does.

Typical usage::

    .venv/bin/python scripts/models/same_graph.py released/solve.onnx new/solve.onnx \\
        --source /data/audio --out local/models/demo/same-graph.json
"""

import argparse
import json
import logging
import sys
from pathlib import Path

import lance
import numpy as np
import onnxruntime
from bundle_check import SETTINGS, feeds

log = logging.getLogger(__name__)

# Fixed before the first run: max abs in model space between the two graphs, CPU.
LIMIT = 1e-5
CLIPS = 2


def main() -> None:
    """Run both graphs over the clips and settings of ``bundle_check`` and write the result.

    :raises SystemExit: The graphs differ by more than the limit.
    """
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("released", type=Path)
    parser.add_argument("new", type=Path)
    parser.add_argument("--source", type=Path, required=True, help="Root with val.lance audio.")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = 4
    sessions = [
        onnxruntime.InferenceSession(path, options, providers=["CPUExecutionProvider"])
        for path in (args.released, args.new)
    ]
    audio = lance.dataset(str(args.source / "val.lance")).take(
        list(range(CLIPS)), columns=["audio"]
    )
    # The parameter width is the graph's own: its noise input's.
    width = next(i.shape[-1] for i in sessions[0].get_inputs() if i.name == "noise")
    noise = np.random.default_rng(0).standard_normal((CLIPS, 1, width)).astype(np.float32)
    cases = []
    for index, clip in enumerate(audio.to_pydict()["audio"]):
        waveform = np.asarray(clip, dtype=np.float32).reshape(1, 2, -1)
        for settings in SETTINGS:
            fed = feeds(waveform, noise[index], settings)
            old, new = (np.asarray(session.run(None, fed)[0]) for session in sessions)
            cases.append(
                {"clip": index, "settings": settings, "max_abs": float(np.abs(old - new).max())}
            )
            log.info("%s", json.dumps(cases[-1]))
    worst = max(case["max_abs"] for case in cases)
    result = {"cases": cases, "max_abs": worst, "limit": LIMIT, "pass": worst <= LIMIT}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1) + "\n")
    if not result["pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
