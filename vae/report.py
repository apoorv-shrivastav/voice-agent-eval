"""Turn a run into a deployment-health readout (Markdown + PNG charts).

The readout is written the way a forward-deployed data scientist would hand it
to a customer: the headline first, then the evidence, then what to change.
"""

from __future__ import annotations

import json
from pathlib import Path

import duckdb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from . import stats  # noqa: E402

SQL_DIR = Path(__file__).resolve().parent.parent / "sql"

# Validated categorical order (colorblind-safe); color follows the entity everywhere.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]
INK, INK_2, GRID = "#191919", "#666666", "#e6e6e6"

REASONS = {
    "misheard_order_number": "Order number misheard",
    "misheard_request": "Request misheard",
    "agent_gap": "Agent gap",
    "agent_brittle": "Agent brittle to formatting",
    "nothing_recognized": "Nothing recognized",
    "unneeded_transfer": "Transferred without need",
    "missed_transfer": "Missed a required transfer",
    "missing_facts": "Answer missing key facts",
    "wrong_order_lookup": "Looked up the wrong order",
    "no_order_lookup": "Never looked up the order",
    "agent_error": "Agent error",
}
STAGES = [("endpoint_s", "Endpointing"), ("asr_s", "Speech recognition"),
          ("agent_s", "Agent first token"), ("tts_s", "First audio (TTS)")]


def channel_label(name: str, cfg_channels: list[dict]) -> str:
    spec = next((c for c in cfg_channels if c["name"] == name), {"kind": "phone"})
    if spec.get("kind") == "clean":
        return "Studio audio" + (f" + noise {spec['snr_db']:g} dB" if spec.get("snr_db") is not None else "")
    if spec.get("snr_db") is None:
        return "Phone line"
    return f"Phone + noise ({spec['snr_db']:g} dB SNR)"


def _style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK_2, labelsize=9, length=0)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _title(ax, title: str, subtitle: str):
    ax.set_title(title, loc="left", fontsize=12, color=INK, fontweight="bold", pad=22)
    ax.text(0, 1.02, subtitle, transform=ax.transAxes, fontsize=9, color=INK_2, va="bottom")


def chart_resolution(df: pd.DataFrame, agent: str, channels: list[str], labels: dict, path: Path):
    fig, ax = plt.subplots(figsize=(7.2, 4.0), dpi=200)
    _style(ax)
    asr_models = list(dict.fromkeys(df["asr_model"]))
    x = np.arange(len(channels))
    lows: list[float] = []
    ends: list[tuple[float, float, str]] = []
    offsets = np.linspace(-0.08, 0.08, len(asr_models)) if len(asr_models) > 1 else [0]
    for i, model in enumerate(asr_models):
        sub = df[(df.agent == agent) & (df.asr_model == model)]
        rates, lo, hi = [], [], []
        for ch in channels:
            c = sub[sub.channel == ch]
            k, n = int(c.resolved.sum()), len(c)
            low, high = stats.wilson_ci(k, n)
            rates.append(100 * k / n if n else np.nan)
            lo.append(100 * low)
            hi.append(100 * high)
        rates = np.array(rates)
        lows += lo
        xs = x + offsets[i]
        ax.errorbar(xs, rates, yerr=[rates - np.array(lo), np.array(hi) - rates], fmt="none",
                    ecolor=SERIES[i], elinewidth=1.2, capsize=0, alpha=0.6, zorder=2)
        ax.plot(xs, rates, color=SERIES[i], linewidth=2, solid_capstyle="round", zorder=3)
        ax.scatter(xs, rates, s=48, color=SERIES[i], edgecolor="white", linewidth=2, zorder=4, label=model)
        ends.append((rates[-1], xs[-1], f"{model}  {rates[-1]:.0f}%"))
    tick = lambda c: labels[c].replace(" + noise (", "\n+ noise ").replace(")", "")  # noqa: E731
    ax.set_xticks(x, [tick(c) for c in channels], fontsize=9, color=INK_2)
    ax.set_xlim(-0.3, len(channels) - 1 + 0.9)
    ymin = max(0, np.floor(min(lows) / 10) * 10)
    ax.set_ylim(ymin, 101)
    # End labels: keep them at least ~5% of the axis apart; a leader line joins a moved label to its point.
    gap = (101 - ymin) * 0.065
    label_x = max(e[1] for e in ends) + 0.12
    placed: list[float] = []
    for y, xe, text in sorted(ends):
        ty = max(y, placed[-1] + gap) if placed else y
        placed.append(ty)
    for (y, xe, text), ty in zip(sorted(ends), placed):
        ax.annotate(text, (xe, y), xytext=(label_x, ty), textcoords="data", va="center", fontsize=9, color=INK,
                    arrowprops=dict(arrowstyle="-", color=GRID, lw=1) if abs(ty - y) > 0.01 else None)
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.0f}%"))
    ax.legend(frameon=False, fontsize=9, ncol=len(asr_models), loc="upper left",
              bbox_to_anchor=(0, -0.17), labelcolor=INK)
    _title(ax, "Resolution rate by speech recognizer and line quality",
           f"Agent: {agent}. Points are the share of calls resolved; whiskers are 95% Wilson intervals.")
    fig.tight_layout()
    fig.savefig(path, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def chart_latency(lat: pd.DataFrame, path: Path):
    sub = lat.reset_index(drop=True)
    multi = sub.agent.nunique() > 1
    row_labels = [f"{a} · {m}" if multi else m for a, m in zip(sub.agent, sub.asr_model)]
    fig, ax = plt.subplots(figsize=(7.2, 0.9 + 0.55 * len(sub)), dpi=200)
    _style(ax)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.grid(axis="y", visible=False)
    y = np.arange(len(sub))
    left = np.zeros(len(sub))
    for i, (col, name) in enumerate(STAGES):
        vals = sub[col].to_numpy()
        ax.barh(y, vals, left=left, height=0.45, color=SERIES[i], edgecolor="white", linewidth=2, label=name)
        left += vals
    for yi, total in zip(y, left):
        ax.text(total + 0.02, yi, f"{total:.2f} s", va="center", fontsize=9, color=INK)
    ax.set_yticks(y, row_labels, fontsize=9, color=INK)
    ax.invert_yaxis()
    ax.set_xlim(0, left.max() * 1.18)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.1f} s"))
    ax.legend(frameon=False, fontsize=8.5, ncol=4, loc="upper left", bbox_to_anchor=(0, -0.18), labelcolor=INK)
    _title(ax, "Where the caller's wait goes",
           "Median seconds from the end of the caller's speech to the first word of the reply.")
    fig.tight_layout()
    fig.savefig(path, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def chart_failures(fail: pd.DataFrame, agent: str, asr_models: list[str], path: Path):
    sub = fail[fail.agent == agent]
    order = sub.groupby("reason").calls.sum().sort_values(ascending=True).index.tolist()
    if not order:
        return False
    fig, ax = plt.subplots(figsize=(7.2, 1.1 + 0.5 * len(order)), dpi=200)
    _style(ax)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.grid(axis="y", visible=False)
    y = np.arange(len(order))
    h = min(0.24, 0.8 / max(1, len(asr_models)))
    for i, model in enumerate(asr_models):
        counts = sub[sub.asr_model == model].set_index("reason").calls.reindex(order).fillna(0).to_numpy()
        pos = y - (i - (len(asr_models) - 1) / 2) * (h + 0.02)   # first series on top, like the legend
        ax.barh(pos, counts, height=h, color=SERIES[i], label=model)
        for p, c in zip(pos, counts):
            if c:
                ax.annotate(f"{c:.0f}", (c, p), xytext=(4, 0), textcoords="offset points",
                            va="center", fontsize=8, color=INK_2)
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    ax.set_yticks(y, [REASONS.get(r, r) for r in order], fontsize=9, color=INK)
    ax.legend(frameon=False, fontsize=9, loc="lower right", labelcolor=INK)
    _title(ax, "Why calls failed", f"Agent: {agent}. Number of unresolved calls by root cause, all channels.")
    fig.tight_layout()
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    return True


def _pct(x: float) -> str:
    return "n/a" if pd.isna(x) else f"{100 * x:.1f}%"


def _md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join("---" for _ in cols) + " |"]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join(lines)


def build(run_dir: str | Path, labels_csv: str | Path | None = None) -> Path:
    run = Path(run_dir)
    meta = json.loads((run / "run.json").read_text())
    cfg = meta["config"]
    con = duckdb.connect(str(run / "results.duckdb"), read_only=True)
    q = lambda name: con.execute((SQL_DIR / f"{name}.sql").read_text()).df()  # noqa: E731
    calls = con.execute("SELECT * FROM calls").df()
    by_cfg, fail, lat, gaps = q("resolution_by_config"), q("failure_reasons"), q("latency_by_stage"), q("intent_gaps")

    channels = [c["name"] for c in cfg["channels"]]
    labels = {c: channel_label(c, cfg["channels"]) for c in channels}
    asr_models = list(cfg["asr"])
    agents = list(dict.fromkeys(calls["agent"]))
    phone = calls[calls.channel != "clean"] if (calls.channel != "clean").any() else calls
    worst_channel = channels[-1]

    out: list[str] = []
    w = out.append
    w(f"# Deployment health readout: Kestrel Outdoor Supply (simulated)\n")
    w(f"Run `{run.name}` · {len(calls):,} scored calls · {meta['scenarios']} scenarios · "
      f"{len(cfg['callers'])} caller voices · {len(channels)} line conditions · "
      f"{len(asr_models)} speech recognizers · {len(agents)} agent(s) · generated by voice-agent-eval {meta['version']}\n")

    # ---- headline --------------------------------------------------------------
    summary = phone.groupby(["agent", "asr_model"]).agg(
        calls=("resolved", "size"), resolved=("resolved", "sum"), ttfa_p50=("ttfa_s", "median"),
        ttfa_p95=("ttfa_s", lambda s: s.quantile(0.95))).reset_index()
    summary["rate"] = summary.resolved / summary.calls
    best = summary.sort_values(["rate", "ttfa_p50"], ascending=[False, True]).iloc[0]
    worst = summary.sort_values("rate").iloc[0]
    phone_fail = phone[~phone.resolved]
    top_reason = phone_fail.reason.value_counts()
    w("## Headline\n")
    headline = (f"On phone lines, **{best.agent} + {best.asr_model}** resolves **{_pct(best.rate)}** of calls "
      f"(95% CI {_pct(stats.wilson_ci(int(best.resolved), int(best.calls))[0])}–"
      f"{_pct(stats.wilson_ci(int(best.resolved), int(best.calls))[1])}), with a median "
      f"{best.ttfa_p50:.2f} s until the caller hears a reply. The weakest setup, **{worst.agent} + "
      f"{worst.asr_model}**, resolves {_pct(worst.rate)}.")
    if len(top_reason):
        share = top_reason.iloc[0] / top_reason.sum()
        headline += (f" The most common failure on phone lines is "
                     f"**{REASONS.get(top_reason.index[0], top_reason.index[0]).lower()}** ({share:.0%} of failed phone calls).")
    w(headline + "\n")

    # ---- resolution ------------------------------------------------------------
    w("## Resolution by speech recognizer and line quality\n")
    for agent in agents:
        img = f"resolution_{agent}.png"
        chart_resolution(calls, agent, channels, labels, run / img)
        w(f"![Resolution rate by recognizer and line quality for {agent}]({img})\n")
    t = by_cfg.copy()
    t["channel"] = t.channel.map(labels)
    t["Resolution (95% CI)"] = [f"{100*r.resolution_rate:.1f}% ({100*stats.wilson_ci(int(r.resolved), int(r.calls))[0]:.0f}–"
                                f"{100*stats.wilson_ci(int(r.resolved), int(r.calls))[1]:.0f})" for r in t.itertuples()]
    t["WER"] = (100 * t.mean_wer).map("{:.1f}%".format)
    t["Order no. heard right"] = t.order_id_accuracy.map(_pct)
    t["Wait p50 / p95"] = [f"{a:.2f} / {b:.2f} s" for a, b in zip(t.ttfa_p50_s, t.ttfa_p95_s)]
    t = t.rename(columns={"agent": "Agent", "asr_model": "Recognizer", "channel": "Line", "calls": "Calls"})
    w(_md_table(t[["Agent", "Recognizer", "Line", "Calls", "Resolution (95% CI)", "WER",
                   "Order no. heard right", "Wait p50 / p95"]]) + "\n")
    w("WER is word error rate on normalized text. \"Order no. heard right\" is the share of order-status "
      "and address calls where the recognizer got all five digits right.\n")

    tables = set(con.execute("SELECT table_name FROM information_schema.tables").df().table_name)
    if "ceiling" in tables:
        ceil = con.execute("SELECT agent, avg(resolved::INT) AS rate, count(*) AS n FROM ceiling GROUP BY agent").df()
        crow = []
        for r in ceil.itertuples():
            ph = phone[phone.agent == r.agent].groupby("asr_model").resolved.mean()
            crow.append({"Agent": r.agent, "Exact text (no speech)": _pct(r.rate),
                         "Best recognizer, phone lines": f"{_pct(ph.max())} ({ph.idxmax()})",
                         "Worst recognizer, phone lines": f"{_pct(ph.min())} ({ph.idxmin()})",
                         "Cost of the voice channel": f"{100*(r.rate - ph.max()):.1f} pts (best) to "
                                                      f"{100*(r.rate - ph.min()):.1f} pts (worst)"})
        w("**Agent ceiling.** Each agent also answered the exact scenario text with no speech in the loop. "
          "That is its ceiling; the gap down to phone-line resolution is what the voice channel costs.\n")
        w(_md_table(pd.DataFrame(crow)) + "\n")
        misses = con.execute("SELECT agent, scenario_id, reason FROM ceiling WHERE NOT resolved ORDER BY agent, scenario_id").df()
        if len(misses):
            w("Scenarios an agent misses even on exact text: " + "; ".join(
                f"{a}: {', '.join(f'{s} ({REASONS.get(x, x).lower()})' for s, x in zip(g.scenario_id, g.reason))}"
                for a, g in misses.groupby("agent")) + ".\n")

    # ---- paired comparison -----------------------------------------------------
    w("## Is the difference real? Paired comparison on identical calls\n")
    key = ["scenario_id", "caller_voice", "channel", "seed"]
    rows = []
    for agent in agents:
        sub = phone[phone.agent == agent]
        ranked = summary[summary.agent == agent].sort_values("rate", ascending=False).asr_model.tolist()
        for other in ranked[1:]:
            a = sub[sub.asr_model == other].set_index(key).sort_index()
            b = sub[sub.asr_model == ranked[0]].set_index(key).sort_index()
            a, b = a.align(b, join="inner", axis=0)
            if len(a) == 0:
                continue
            m = stats.mcnemar_exact(a.resolved.to_numpy(), b.resolved.to_numpy())
            lo, hi = stats.paired_diff_ci(a.resolved.to_numpy(), b.resolved.to_numpy(),
                                          a.index.get_level_values("scenario_id").to_numpy())
            rows.append({"Agent": agent, "Comparison": f"{ranked[0]} vs {other}", "Paired calls": len(a),
                         "Difference": f"{100*m['diff']:+.1f} pts", "95% CI (cluster bootstrap)": f"{100*lo:+.1f} to {100*hi:+.1f}",
                         f"Only {ranked[0]} resolved": m["only_b"], f"Only other resolved": m["only_a"],
                         "McNemar p": f"{m['p_value']:.3g}"})
    if rows:
        w("Each call is replayed through both recognizers, so the comparison is paired. The interval resamples "
          "whole scenarios, because calls built from the same scenario are not independent.\n")
        w(_md_table(pd.DataFrame(rows)) + "\n")

    # ---- agent comparison ------------------------------------------------------
    if len(agents) > 1:
        w("## Agent comparison on identical calls\n")
        w("Every agent answered the same recognized transcripts, so agents are compared call by call "
          "(phone lines only).\n")
        arows = []
        rates = phone.groupby("agent").resolved.mean().sort_values(ascending=False)
        lead = rates.index[0]
        akey = ["scenario_id", "caller_voice", "channel", "seed", "asr_model"]
        for other in rates.index[1:]:
            a = phone[phone.agent == other].set_index(akey).sort_index()
            b = phone[phone.agent == lead].set_index(akey).sort_index()
            a, b = a.align(b, join="inner", axis=0)
            m = stats.mcnemar_exact(a.resolved.to_numpy(), b.resolved.to_numpy())
            lo, hi = stats.paired_diff_ci(a.resolved.to_numpy(), b.resolved.to_numpy(),
                                          a.index.get_level_values("scenario_id").to_numpy())
            arows.append({"Comparison": f"{lead} vs {other}", "Paired calls": len(a),
                          f"{lead}": _pct(b.resolved.mean()), "Other": _pct(a.resolved.mean()),
                          "Difference": f"{100*m['diff']:+.1f} pts", "95% CI": f"{100*lo:+.1f} to {100*hi:+.1f}",
                          "McNemar p": f"{m['p_value']:.3g}"})
        w(_md_table(pd.DataFrame(arows)) + "\n")
        tok = calls.groupby("agent")[["input_tokens", "output_tokens", "agent_ttft_s"]].mean()
        if tok.input_tokens.sum() > 0:
            tok = tok.reset_index().rename(columns={"agent": "Agent"})
            tok["Input tokens / call"] = tok.input_tokens.round(0).astype(int)
            tok["Output tokens / call"] = tok.output_tokens.round(0).astype(int)
            tok["Mean agent first token"] = tok.agent_ttft_s.map("{:.2f} s".format)
            w(_md_table(tok[["Agent", "Input tokens / call", "Output tokens / call", "Mean agent first token"]]) + "\n")

    # ---- reliability -----------------------------------------------------------
    noisy = [c["name"] for c in cfg["channels"] if c.get("snr_db") is not None]
    if noisy and cfg.get("noise_seeds", 1) > 1:
        w("## Reliability: pass^k across repeated noisy calls\n")
        w(f"Each noisy call was replayed with {cfg['noise_seeds']} independent noise draws. pass^k is the share of "
          "calls resolved on **every** draw (what a customer experiences repeatedly); pass@k is the share "
          "resolved on at least one.\n")
        rel = []
        for (agent, model), sub in calls[calls.channel.isin(noisy)].groupby(["agent", "asr_model"]):
            items = sub.groupby(["scenario_id", "caller_voice", "channel"]).resolved.apply(list).to_dict()
            pk = stats.pass_k(items)
            rel.append({"Agent": agent, "Recognizer": model, "k": pk["k"], "Calls": pk["items"],
                        "pass^k": _pct(pk["pass_hat_k"]), "pass@k": _pct(pk["pass_at_k"]),
                        "Gap": f"{100*(pk['pass_at_k']-pk['pass_hat_k']):.1f} pts"})
        w(_md_table(pd.DataFrame(rel)) + "\n")

    # ---- latency ---------------------------------------------------------------
    w("## Latency: where the caller's wait goes\n")
    chart_latency(lat, run / "latency.png")
    w("![Latency breakdown by stage](latency.png)\n")
    lt = lat.copy()
    for col, name in STAGES + [("ttfa_p50_s", "Total p50"), ("ttfa_p95_s", "Total p95")]:
        lt[name] = lt[col].map("{:.2f} s".format)
    lt["ASR real-time factor"] = lt.asr_real_time_factor.map("{:.3f}".format)
    lt = lt.rename(columns={"agent": "Agent", "asr_model": "Recognizer"})
    w(_md_table(lt[["Agent", "Recognizer"] + [n for _, n in STAGES] + ["Total p50", "Total p95", "ASR real-time factor"]]) + "\n")
    w(f"Endpointing is a fixed {cfg['endpointing_ms']} ms setting. Recognition here is offline (whole utterance), "
      "an upper bound on what a streaming recognizer adds after the caller stops. Agent time is time to the "
      "first speakable token; TTS time is until the first sentence of audio is ready.\n")

    # ---- failures ----------------------------------------------------------------
    w("## Why calls failed\n")
    for agent in agents:
        img = f"failures_{agent}.png"
        if chart_failures(fail, agent, asr_models, run / img):
            w(f"![Failure reasons for {agent}]({img})\n")
    ft = fail.copy()
    ft["reason"] = ft.reason.map(lambda r: REASONS.get(r, r))
    ft["share_of_failures"] = ft.share_of_failures.map(_pct)
    ft = ft.rename(columns={"agent": "Agent", "asr_model": "Recognizer", "reason": "Root cause",
                            "calls": "Calls", "share_of_failures": "Share of failures"})
    w(_md_table(ft) + "\n")
    w("**Request misheard**: the agent handles the exact words correctly, but the recognizer changed their meaning. "
      "**Agent gap**: the agent fails that scenario even on the exact words, so a better recognizer won't help. "
      "**Agent brittle to formatting**: the words were recognized correctly, but punctuation or casing changed the answer.\n")
    examples = phone_fail[phone_fail.reason == "misheard_order_number"].head(4)
    if len(examples):
        w("Examples of misheard order numbers (what the caller said → what the recognizer heard):\n")
        for r in examples.itertuples():
            w(f"- \"{r.reference}\" → \"{r.transcript}\" ({r.asr_model}, {labels[r.channel]})")
        w("")

    # ---- intents -----------------------------------------------------------------
    w("## Which requests fail most on phone lines\n")
    gt = gaps.copy()
    gt["resolution_rate"] = gt.resolution_rate.map(_pct)
    gt["failures"] = gt.failures.astype(int)
    gt["top_reason"] = gt.top_reason.map(lambda r: REASONS.get(r, "") if isinstance(r, str) else "")
    gt = gt.rename(columns={"agent": "Agent", "intent": "Request type", "calls": "Calls",
                            "resolution_rate": "Resolution", "failures": "Failures", "top_reason": "Top root cause"})
    w(_md_table(gt) + "\n")

    # ---- judge calibration ---------------------------------------------------------
    if "judge_resolved" in calls.columns and calls.judge_resolved.notna().any():
        w("## Can an LLM judge replace the oracle? Calibration\n")
        jt = []
        for (agent, ch), sub in calls[calls.judge_resolved.notna()].groupby(["agent", "channel"]):
            j, o = sub.judge_resolved.astype(bool).tolist(), sub.resolved.astype(bool).tolist()
            false_pass = np.mean([a and not b for a, b in zip(j, o)])
            jt.append({"Agent": agent, "Line": labels.get(ch, ch), "Calls": len(sub),
                       "Oracle resolution": _pct(np.mean(o)), "Judge resolution": _pct(np.mean(j)),
                       "Agreement": _pct(np.mean(np.array(j) == np.array(o))),
                       "Cohen's kappa": f"{stats.cohen_kappa(j, o):.2f}", "Judge false passes": _pct(false_pass)})
        w("The judge sees only what a live deployment sees (the recognized transcript, the reply and the tool "
          "calls). A false pass is a call the judge marks resolved that the oracle, which knows what the caller "
          "really said, marks failed.\n")
        w(_md_table(pd.DataFrame(jt)) + "\n")
    if labels_csv and Path(labels_csv).exists():
        lab = pd.read_csv(labels_csv)
        merged = calls.merge(lab, on="call_id")
        if len(merged):
            k = stats.cohen_kappa(merged.human_resolved.astype(bool).tolist(), merged.resolved.astype(bool).tolist())
            w(f"Human labels: {len(merged)} calls, agreement with the oracle "
              f"{_pct((merged.human_resolved.astype(bool) == merged.resolved).mean())}, Cohen's kappa {k:.2f}.\n")

    # ---- recommendations -----------------------------------------------------------
    w("## Recommendations\n")
    recs = []
    shares = (top_reason / top_reason.sum()) if len(top_reason) else pd.Series(dtype=float)
    voice_share = float(shares.reindex(["nothing_recognized", "misheard_order_number", "misheard_request"]).fillna(0).sum())
    if len(shares):
        recs.append(f"**Most failures are the voice channel's, not the agent's.** In {voice_share:.0%} of failed phone calls "
                    "the recognizer dropped, misheard or garbled the request, and the agent handles the exact words correctly. "
                    f"The other {1 - voice_share:.0%} are agent problems that need content or logic fixes.")
    if shares.get("misheard_order_number", 0) >= 0.15:
        recs.append(f"**Confirm order numbers before acting.** {shares['misheard_order_number']:.0%} of failed phone calls "
                    "trace to a misheard order number. Read the number back (\"I heard 4-8-2-1-3, is that right?\") "
                    "or offer keypad entry, and normalize digit homophones (\"for\" → 4, \"oh\" → 0) before lookup.")
    if shares.get("misheard_request", 0) >= 0.15:
        ex = phone_fail[(phone_fail.reason == "misheard_request") & (phone_fail.wer > 0)]
        ex = ex.sort_values("wer").iloc[0] if len(ex) else None
        example = f' (\"{ex.reference}\" was heard as \"{ex.transcript}\")' if ex is not None else ""
        recs.append(f"**Ask instead of guessing when the request is unclear.** {shares['misheard_request']:.0%} of failed "
                    f"phone calls are requests the recognizer garbled{example}. When retrieval confidence is low, ask one "
                    "short clarifying question rather than answering the wrong question.")
    if len(summary[summary.agent == best.agent]) > 1:
        alt = summary[(summary.agent == best.agent) & (summary.asr_model != best.asr_model)].sort_values("rate").iloc[-1]
        recs.append(f"**Use {best.asr_model} for speech recognition.** On phone lines it resolves {_pct(best.rate)} vs "
                    f"{_pct(alt.rate)} for the next best ({alt.asr_model}), at a median wait of {best.ttfa_p50:.2f} s vs "
                    f"{alt.ttfa_p50:.2f} s. Check the paired comparison above before committing.")
    stage_medians = lat[(lat.agent == best.agent) & (lat.asr_model == best.asr_model)][[c for c, _ in STAGES]].iloc[0]
    biggest = stage_medians.idxmax()
    recs.append(f"**Attack the largest latency stage first: {dict(STAGES)[biggest].lower()}** "
                f"({stage_medians[biggest]:.2f} s of a {stage_medians.sum():.2f} s median wait)."
                + (" Tune the endpointing silence threshold per customer, or use a turn-detection model."
                   if biggest == "endpoint_s" else ""))
    if "ceiling" in tables:
        gap_rows = con.execute("SELECT DISTINCT scenario_id FROM ceiling WHERE NOT resolved ORDER BY 1").df()
        if len(gap_rows):
            recs.append(f"**Close the agent gaps:** scenario(s) {', '.join(gap_rows.scenario_id)} fail even on the exact "
                        "text, so no recognizer will fix them; they need better content, retrieval or escalation rules.")
    weak = gaps.sort_values("resolution_rate").iloc[0] if len(gaps) else None
    if weak is not None and weak.resolution_rate < 0.95:
        recs.append(f"**Fix the weakest request type: {weak.intent.replace('_', ' ')}** "
                    f"({_pct(weak.resolution_rate)} resolved on phone lines; top cause: "
                    f"{REASONS.get(weak.top_reason, 'n/a').lower()}).")
    for i, r in enumerate(recs, 1):
        w(f"{i}. {r}")
    w("")

    # ---- sizing a live test ----------------------------------------------------------
    p = float(best.rate)
    w("## Sizing a live A/B test\n")
    if 0.05 < p < 0.95:
        w(f"From a {_pct(p)} baseline, detecting a 5-point change in resolution with 80% power at α = 0.05 needs "
          f"about **{stats.n_per_arm(p, min(0.99, p + 0.05)):,} calls per arm** (lift) or "
          f"**{stats.n_per_arm(p, p - 0.05):,}** (drop). Randomize by caller, not by call, so repeat callers "
          "don't contaminate both arms.\n")
    else:
        w(f"The baseline is {_pct(p)}, too close to the boundary for a normal-approximation power estimate; "
          "use a larger and harder scenario set first.\n")

    w("## Method and limitations\n")
    w("- Calls are simulated: each scenario's caller line is synthesized (Piper voices), passed through a phone "
      "channel (background noise at a set SNR, 300–3400 Hz band, 8 kHz, G.711 mu-law), recognized, answered by "
      "the agent, and scored.\n"
      "- The oracle judge knows the truth: the expected outcome, the order that had to be looked up, and the facts "
      "the answer had to contain. Real deployments don't have it; calibrate an LLM judge or human labels against it.\n"
      "- Single-turn calls only; no barge-in, clarification turns or call-level resolution yet.\n"
      "- Synthetic voices are cleaner and more uniform than real callers, so real-world WER will be higher.\n"
      "- Latency was measured on this machine's CPU; GPUs and streaming recognition change the numbers.\n")
    path = run / "report.md"
    path.write_text("\n".join(out))
    return path
