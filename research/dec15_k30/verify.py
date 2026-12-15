"""Check an encoder against the December 15 snapshot without publishing anything."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from check_costs import cost


def verify(path, judge):
    sys.path.insert(0, str(judge / "scripts"))
    import score_all
    from witsenhausen.controllers import controller_from_spec
    from witsenhausen.evaluator import evaluate

    baseline = json.loads((HERE / "baseline.json").read_text(encoding="utf-8"))
    tolerance = score_all.load_json(judge / "data" / "settings.json")["record_rule"]["tolerance"]
    if baseline["record_rule"]["tolerance"] != tolerance:
        raise ValueError("The saved and local ranking rules differ")
    spec = json.loads(path.read_text(encoding="utf-8"))
    controller = controller_from_spec(spec)
    errors = score_all.size_problems(controller, 5.)
    if errors:
        raise ValueError(errors)
    result = evaluate(controller, k=.3, sigma=5.)
    if result.evaluator_version != baseline["evaluator_version"]:
        raise ValueError("The saved and local evaluator versions differ")
    errors = score_all.result_problems(result)
    if errors:
        raise ValueError(errors)
    # Repeat with narrower panels. The default evaluation above controls ranking.
    finer = evaluate(controller, k=.3, sigma=5., panel_width=.125, order=18, check=False)
    direct = {f"{n} / {h:g}": cost(.3, spec, n, h)
              for n, h in [(8,.0625), (12,.03125), (16,.025)]}
    spread = max(abs(c-result.cost) for c in [finer.cost, *direct.values()])
    if spread > 2.e-15:
        raise ArithmeticError(f"Independent integration differs by {spread:g}")
    base = baseline["entries"]
    best = min(base, key=lambda x: x["result"]["cost"])
    entry = dict(id="local-k30", name="Adaptive Lobatto projection", date="2026-12-15",
                 authors=["lyjlcbhtq"], result=result.to_dict())
    entries = [*base, entry]
    record, _ = score_all.assign_records(entries, tolerance)
    ranks = score_all.ranked(entries, tolerance)
    gap = result.cost - best["result"]["cost"]
    margin = tolerance + best["result"]["error_estimate"] + result.error_estimate
    return {
        "status": "local comparison only",
        "controller_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "official_evaluator": result.to_dict(),
        "alternate_panel_cost": finer.cost,
        "direct_integration": direct,
        "largest_check_difference": spread,
        "leaderboard_generated_at": baseline["generated_at"],
        "leader_cost": best["result"]["cost"],
        "leader_pieces": best["result"]["n_pieces"],
        "cost_minus_leader": gap,
        "fixed_tolerance": tolerance,
        "total_tolerance": margin,
        "inside_fixed_tolerance": abs(gap) < tolerance,
        "record_holder_in_local_comparison": record["id"],
        "local_ranking": [{k: e[k] for k in ("id","rank","tied","is_record")} for e in ranks],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--judge", type=Path, default=HERE.parents[1])
    parser.add_argument("--infile", type=Path, default=HERE / "controller.json")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    report = verify(args.infile, args.judge.resolve())
    text = json.dumps(report, indent=2)
    if args.out:
        args.out.write_text(text+"\n", encoding="utf-8", newline="\n")
    print(text)
