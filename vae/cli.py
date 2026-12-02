"""Command-line entry point: `vae <command>`."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def cmd_models(args):
    from .models import REGISTRY, download, is_downloaded
    from .runner import load_config, models_for
    keys = models_for(load_config(args.config)) if args.config else list(REGISTRY)
    for k in keys:
        spec = REGISTRY[k]
        state = "ok" if is_downloaded(k) else "missing"
        print(f"{k:20s} {spec.kind:4s} {spec.size_mb:4d} MB  {state:8s} {spec.notes}")
    if args.download:
        for k in keys:
            download(k)
        print("all models present")


def cmd_run(args):
    from .report import build
    from .runner import run
    out = run(args.config, args.out, args.limit)
    if not args.no_report:
        print(f"report: {build(out)}")


def cmd_report(args):
    from .report import build
    print(f"report: {build(args.run, args.labels)}")


def cmd_judge(args):
    """Add LLM-judge verdicts to an existing run (needs ANTHROPIC_API_KEY)."""
    import duckdb
    import json as _json
    from .agents.base import AgentResult  # noqa: F401
    from .judge import ClaudeJudge
    from .kb import kb_as_text, load_kb
    from .runner import load_config
    run = Path(args.run)
    cfg = _json.loads((run / "run.json").read_text())["config"]
    judge = ClaudeJudge(kb_as_text(load_kb(Path(cfg["data"]) / "kb")), model=args.model)
    con = duckdb.connect(str(run / "results.duckdb"))
    df = con.execute("SELECT * FROM calls").df()
    memo: dict = {}
    verdicts = []
    for i, r in enumerate(df.itertuples(), 1):
        key = (r.transcript, r.response, r.outcome)
        if key not in memo:
            memo[key] = judge.grade(r.transcript, r.response, _json.loads(r.tool_calls), r.outcome == "transfer")
        verdicts.append(memo[key])
        if i % 50 == 0:
            print(f"  judged {i}/{len(df)} ({len(memo)} unique)")
    import pandas as pd
    for col in ("judge_resolved", "judge_grounded", "judge_rationale", "judge_error"):
        df[col] = [v.get(col) for v in verdicts]
    con.execute("CREATE OR REPLACE TABLE calls AS SELECT * FROM df")
    df.to_csv(run / "calls.csv", index=False)
    errors = sum(1 for v in verdicts if v.get("judge_error"))
    print(f"judged {len(df)} calls ({len(memo)} API calls, {errors} errors); rebuild the report with `vae report {run}`")


def cmd_bench(args):
    """Time each TTS voice on typical agent replies: time to first audio and real-time factor."""
    import statistics
    from .models import REGISTRY, is_downloaded
    from .tts import Voice, synthesize
    replies = [
        "Your order shipped with UPS on November 30 and should arrive on December 4.",
        "You can return unused items within 30 days of delivery for a full refund.",
        "Let me connect you with a specialist who can help with that.",
        "Express shipping takes 1 to 2 business days and costs 19 dollars.",
        "Good news, your order hasn't shipped yet, so I can update the address for you.",
    ]
    voices = args.voices or [k for k, s in REGISTRY.items() if s.kind == "tts" and is_downloaded(k)]
    print(f"{'voice':12s} {'first audio p50':>16s} {'real-time factor':>17s}")
    for v in voices:
        voice = Voice.parse(v)
        synthesize("Warm up.", voice)
        runs = [synthesize(t, voice) for t in replies]
        first = statistics.median(r.first_audio_s for r in runs)
        rtf = statistics.median(r.total_s / r.duration_s for r in runs)
        print(f"{voice.name:12s} {first:>14.3f} s {rtf:>17.3f}")


def cmd_label(args):
    """Hand-label calls to calibrate judges. Writes call_id,human_resolved to a CSV."""
    import csv
    import duckdb
    run = Path(args.run)
    out = Path(args.out or run / "labels.csv")
    done = set()
    if out.exists():
        with open(out) as f:
            done = {row["call_id"] for row in csv.DictReader(f)}
    con = duckdb.connect(str(run / "results.duckdb"), read_only=True)
    sample = con.execute("SELECT call_id, reference, transcript, response, outcome, tool_calls FROM calls "
                         "USING SAMPLE reservoir(? ROWS) REPEATABLE (7)", [args.n]).df()
    new_file = not out.exists()
    with open(out, "a", newline="") as f:
        w = csv.writer(f)
        if new_file:
            w.writerow(["call_id", "human_resolved"])
        for r in sample.itertuples():
            if r.call_id in done:
                continue
            print("\n" + "-" * 70)
            print(f"CALLER SAID : {r.reference}")
            print(f"AGENT HEARD : {r.transcript}")
            print(f"TOOLS       : {r.tool_calls}")
            print(f"AGENT SAID  : {r.response}  [{r.outcome}]")
            ans = input("Resolved? [y/n/s=skip/q=quit] ").strip().lower()
            if ans == "q":
                break
            if ans in ("y", "n"):
                w.writerow([r.call_id, ans == "y"])
                f.flush()
    print(f"labels saved to {out}; use them with `vae report {run} --labels {out}`")


def main(argv=None):
    p = argparse.ArgumentParser(prog="vae", description="Evaluate phone AI agents on simulated calls.")
    sub = p.add_subparsers(dest="command", required=True)

    s = sub.add_parser("models", help="list (and optionally download) speech models")
    s.add_argument("--config", help="only the models this config needs")
    s.add_argument("--download", action="store_true")
    s.set_defaults(func=cmd_models)

    s = sub.add_parser("run", help="simulate calls and score them")
    s.add_argument("--config", default="configs/demo.yaml")
    s.add_argument("--out", help="output folder (default runs/<name>-<timestamp>)")
    s.add_argument("--limit", type=int, help="use only N scenarios (keeps the intent mix)")
    s.add_argument("--no-report", action="store_true")
    s.set_defaults(func=cmd_run)

    s = sub.add_parser("report", help="rebuild the readout for a run")
    s.add_argument("run")
    s.add_argument("--labels", help="CSV of human labels from `vae label`")
    s.set_defaults(func=cmd_report)

    s = sub.add_parser("judge", help="add Claude LLM-as-judge verdicts to a run")
    s.add_argument("run")
    s.add_argument("--model", default="claude-opus-5-5")
    s.set_defaults(func=cmd_judge)

    s = sub.add_parser("bench", help="time TTS voices on this machine")
    s.add_argument("voices", nargs="*", help="e.g. piper-amy kokoro:3 (default: all downloaded)")
    s.set_defaults(func=cmd_bench)

    s = sub.add_parser("label", help="hand-label a sample of calls")
    s.add_argument("run")
    s.add_argument("-n", type=int, default=50)
    s.add_argument("--out")
    s.set_defaults(func=cmd_label)

    args = p.parse_args(argv)
    args.func(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
