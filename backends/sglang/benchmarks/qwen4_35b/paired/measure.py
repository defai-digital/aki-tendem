"""Measure every readout order per prompt on a single, otherwise idle CUDA server."""

import itertools
import json
import random

ARMS = ("stock", "ranked", "compact", "stock_repeat")
WILLIAMS = ((0, 1, 3, 2), (1, 2, 0, 3), (2, 3, 1, 0), (3, 0, 2, 1))


def direct_repeats(base, cases, generate):
    for index in (0, 2, 1):
        generate(base, cases[index], 24)
    for case in cases:
        generate(base, case)
    rows = []
    for rep in range(6):
        order = list(range(len(cases)))
        random.Random(42 + rep).shuffle(order)
        for index in order:
            rows.append(dict(generate(base, cases[index]), rep=rep, arm="direct"))
    return rows


def measure_graphs(base, cases, generate, control, server_log, *, null_output=None):
    fixed = null_output is None
    orders = WILLIAMS if fixed else list(itertools.permutations(range(3)))
    seed = 123 if fixed else 42
    rows = []
    with control.open("r+b", buffering=0) as selector:

        def request(case, lane, cap=None):
            length = (cap or 64) if fixed else cap
            selector.seek(0)
            selector.write(bytes([lane, 255]))
            row = generate(base, case, length, ignore_eos=fixed)
            selector.seek(1)
            if selector.read(1) != bytes([lane]):
                raise ValueError("incorrect or missing draft graph replay")
            if fixed and len(row["token_ids"]) != length:
                raise ValueError("fixed-length request stopped early")
            return dict(row, arm=ARMS[lane])

        for index in (0, 2, 1):
            for lane in range(3):
                request(cases[index], lane, 24)
        for case in cases:
            for lane in range(len(ARMS)):
                request(case, lane)
        log = server_log.read_text()
        for index, arm in enumerate(ARMS):
            if (
                f"TENDEM_CAPTURED {arm} " not in log
                or f"TENDEM_REPLAY {index}" not in log
            ):
                raise RuntimeError(f"missing graph capture or replay for {arm}")
        if null_output is not None:
            control_rows = [
                request(case, lane)
                for i, case in enumerate(cases)
                for lane in ((0, 3) if i % 2 == 0 else (3, 0))
            ]
            null_output.write_text(json.dumps(control_rows) + "\n")
        for rep in range(len(orders)):
            indices = list(range(len(cases)))
            random.Random(seed + rep).shuffle(indices)
            for i in indices:
                for slot, lane in enumerate(orders[(i + rep) % len(orders)]):
                    rows.append(dict(request(cases[i], lane), rep=rep, slot=slot))
    return rows
