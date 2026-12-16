"""Offline Phase 0 CLI. stdout is reserved for JSON or one JSON object per trial."""
import argparse
from contextlib import redirect_stdout
from datetime import datetime, timezone
import json
import logging
import sys
from uuid import uuid4

# Legacy modules bind logging.StreamHandler(sys.stdout) during import.
with redirect_stdout(sys.stderr):
    from .legacy import BARS, DEFAULT, benchmark, digest, market, scenario, simulate, snapshot
    from .market import WARMUP


def candidate(value):
    try:
        fast, slow, signal = map(int, value.split(","))
    except ValueError:
        raise argparse.ArgumentTypeError("expected fast,slow,signal integers") from None
    if not (1 < fast < slow and signal >= 2 and slow + signal - 2 <= WARMUP):
        raise argparse.ArgumentTypeError("need 2 <= fast < slow, signal >= 2, slow + signal <= 302")
    return fast, slow, signal


def probe(args):
    # One dataset per batch; each candidate starts with a new account.
    study = args.study or uuid4().hex
    with market(args.bars):
        for params in dict.fromkeys(args.candidate or [DEFAULT]):
            spec = scenario(args.bars, params)
            record = {
                "study_id": study, "trial_id": uuid4().hex,
                "parent_trial_id": args.parent, "origin": args.origin,
                "hypothesis": args.hypothesis, "scenario": spec, "scenario_id": digest(spec),
                "started_at": datetime.now(timezone.utc).isoformat(),
            }
            try:
                summary, _ = simulate(args.bars, params)
            except Exception as exc:
                # Preserve the failing candidate for downstream consumers and fail the batch.
                record.update(status="failed", error={"type": type(exc).__name__, "message": str(exc)},
                              completed_at=datetime.now(timezone.utc).isoformat())
                yield record
                raise
            record.update(status="completed", summary=summary,
                          completed_at=datetime.now(timezone.utc).isoformat())
            yield record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("snapshot", help="deterministic legacy outcome")
    perf = commands.add_parser("bench", help="warm-cache timings in milliseconds")
    perf.add_argument("--repeat", type=int, default=3)
    trials = commands.add_parser("probe", help="offline MACD trial trace (JSONL)")
    for sub in (perf, trials):
        sub.add_argument("--bars", type=int, default=BARS)
    trials.add_argument("--candidate", type=candidate, action="append", metavar="FAST,SLOW,SIGNAL")
    trials.add_argument("--study")
    trials.add_argument("--parent", help="previous trial ID")
    trials.add_argument("--origin", choices=("agent", "user"), required=True)
    trials.add_argument("--hypothesis", required=True)
    args = parser.parse_args()
    if args.command != "snapshot" and not 30 <= args.bars <= 1_000_000:
        parser.error("--bars must be between 30 and 1000000")
    if args.command == "bench" and args.repeat < 1:
        parser.error("--repeat must be positive")
    if args.command == "probe" and args.parent and not args.study:
        parser.error("--parent requires --study")
    if args.command == "probe" and not args.hypothesis.strip():
        parser.error("--hypothesis cannot be blank")

    # Suppress per-query INFO messages while leaving warnings visible on stderr.
    logging.disable(logging.INFO)
    output = sys.stdout
    with redirect_stdout(sys.stderr):
        if args.command == "snapshot":
            results = [snapshot()]
        elif args.command == "bench":
            results = [benchmark(args.bars, args.repeat)]
        else:
            results = probe(args)
        for result in results:
            print(json.dumps(result, ensure_ascii=False, sort_keys=True, allow_nan=False),
                  file=output, flush=True)


if __name__ == "__main__":
    main()
