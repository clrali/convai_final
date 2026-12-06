"""Summarise the 6-turn ablation: does rule-following decay over a longer dialogue?

    python ablations/long_dialogues/analyze.py     # -> results/analysis.json, report.md, turn_accuracy.png

Per method, rule and condition:
  acc_by_turn      turn accuracy at positions 1..6
  success_3 / _6   all of turns 1-3 correct / all 6 correct
  decay            mean accuracy on turns 4-6 minus turns 1-3 (C4: minus turns 2-3, the
                   post-revision turns of the first half), with a 95% paired bootstrap CI
                   over scenarios. Negative = the rule is followed less later on.
  c4_post_success  all post-revision turns correct (turns 2-3 / turns 2-6)
  *_ci             95% bootstrap CI over scenarios for success_6 and both C4 post-revision
                   successes (each scenario's 0/1 outcome resampled, same scheme as decay)
  match_main       share of turn 1-3 predictions identical to the main 3-turn validation
                   run of the same method (inputs are identical there, so ~1.0 is expected)
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
METHODS = [("unedited", "Unedited", "#8f8e88"), ("prompting", "Saved-rule prompting", "#2a78d6"),
           ("sft_lora", "LoRA fine-tuning", "#eb6834"), ("rome", "ROME", "#1baf7a"), ("wsp", "WSP", "#6250d6")]
CONDS = ["C1", "C2", "C3", "C4"]


def load_records(p):
    return [json.loads(l) for l in open(p) if l.strip()]


def by_dialogue(recs):
    d = defaultdict(dict)
    for r in recs:
        d[(r["scenario_id"], r["condition"])][r["turn"]] = r
    return d


def boot_ci(x, n=5000, seed=0):
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, len(x), (n, len(x)))].mean(1)
    return float(x.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def ci_dict(x):
    m, lo, hi = boot_ci(x)
    return {"mean": m, "lo": lo, "hi": hi}


def fmt_ci(d):
    return f"{100 * d['mean']:.1f} ({100 * d['lo']:.1f}, {100 * d['hi']:.1f})"


def analyse(recs, main_recs=None):
    dl = by_dialogue(recs)
    main = by_dialogue(main_recs) if main_recs else None
    out = {}
    for c in CONDS:
        ds = [v for (sid, cc), v in dl.items() if cc == c and len(v) == 6]
        if not ds:
            continue
        acc = np.array([[v[t]["correct"] for t in range(6)] for v in ds], float)
        early = acc[:, 1:3] if c == "C4" else acc[:, 0:3]
        diff = acc[:, 3:6].mean(1) - early.mean(1)
        m, lo, hi = boot_ci(diff)
        s6 = acc.all(1)
        res = {"n": len(ds), "acc_by_turn": acc.mean(0).round(4).tolist(),
               "success_3": float(acc[:, :3].all(1).mean()), "success_6": float(s6.mean()),
               "success_6_ci": ci_dict(s6), "decay": {"diff": m, "lo": lo, "hi": hi}}
        if c == "C4":
            p3, p6 = acc[:, 1:3].all(1), acc[:, 1:6].all(1)
            res["c4_post_success_3"], res["c4_post_success_3_ci"] = float(p3.mean()), ci_dict(p3)
            res["c4_post_success_6"], res["c4_post_success_6_ci"] = float(p6.mean()), ci_dict(p6)
        if c == "C3":
            el = [v[t] for v in ds for t in range(6) if v[t]["overapp_eligible"]]
            from_scoring = __import__("wspmol.scoring", fromlist=["is_overapplication"]).is_overapplication
            res["overapp_first_half"] = _rate([r for r in el if r["turn"] < 3], from_scoring)
            res["overapp_second_half"] = _rate([r for r in el if r["turn"] >= 3], from_scoring)
        if main:
            same = [v[t]["pred"] == main[k][t]["pred"] for k, v in dl.items()
                    if k[1] == c and k in main for t in range(3)]
            res["match_main"] = float(np.mean(same)) if same else None
        out[c] = res
    return out


def _rate(rs, f):
    return float(np.mean([f(r) for r in rs])) if rs else None


def plot(A, path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return False
    rules = [r for r in ("chlorine", "mass") if r in A]
    fig, axes = plt.subplots(len(rules), 4, figsize=(16, 3.6 * len(rules)), sharey=True, squeeze=False)
    for i, rule in enumerate(rules):
        for j, c in enumerate(CONDS):
            ax = axes[i][j]
            for m, label, color in METHODS:
                v = A[rule].get(m, {}).get(c)
                if v:
                    ax.plot(range(1, 7), [100 * x for x in v["acc_by_turn"]], marker="o", ms=5, lw=2,
                            color=color, label=label)
            ax.axvline(3.5, color="#999999", lw=1, ls="--")
            ax.set_xticks(range(1, 7))
            ax.set_ylim(0, 102)
            ax.grid(axis="y", color="#dddddd")
            ax.spines[["top", "right"]].set_visible(False)
            ax.set_title(f"{'Rule A (no Cl)' if rule == 'chlorine' else 'Rule B (MW ≤ 250)'}, {c}", fontsize=11)
            if j == 0:
                ax.set_ylabel("Turn accuracy (%)")
            if i == len(rules) - 1:
                ax.set_xlabel("Turn")
    h, l = axes[0][0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=len(l), frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(path, dpi=150)
    return True


def pct(x):
    return "n/a" if x is None else f"{100 * x:.1f}"


def main():
    res_dir = HERE / "results"
    A = {}
    for rule_dir in sorted(p for p in res_dir.glob("*") if p.is_dir()):
        for mdir in sorted(p for p in rule_dir.glob("*") if (p / "predictions.jsonl").exists()):
            main_p = ROOT / "results" / "validation" / rule_dir.name / mdir.name / "predictions.jsonl"
            A.setdefault(rule_dir.name, {})[mdir.name] = analyse(
                load_records(mdir / "predictions.jsonl"), load_records(main_p) if main_p.exists() else None)
    if not A:
        sys.exit(f"no predictions under {res_dir}")
    (res_dir / "analysis.json").write_text(json.dumps(A, indent=2))
    order = [m for m, _, _ in METHODS]
    L = ["# Ablation: 6-turn dialogues (validation)", "",
         "Turns 1-3 are identical to the main experiment; turns 4-6 add a second rel/none/comply",
         "cycle (C1-C3) or three more post-revision lists (C4). Decay = accuracy on turns 4-6 minus",
         "turns 1-3 (C4: turns 2-3), percentage points, 95% paired bootstrap CI over scenarios.",
         "Success 6 and C4 post-revision success show 95% bootstrap CIs over scenarios.", ""]
    for rule in A:
        L += [f"## {rule}", "",
              "| Method | Cond | n | Acc by turn 1..6 (%) | Success 3 | Success 6 | Decay (pts) | Match main |",
              "|---|---|---|---|---|---|---|---|"]
        for m in sorted(A[rule], key=lambda k: (order.index(k) if k in order else 99, k)):
            for c, v in A[rule][m].items():
                dec = v["decay"]
                L.append(f"| {m} | {c} | {v['n']} | {' / '.join(f'{100 * x:.0f}' for x in v['acc_by_turn'])} | "
                         f"{pct(v['success_3'])} | {fmt_ci(v['success_6_ci'])} | "
                         f"{100 * dec['diff']:+.1f} ({100 * dec['lo']:+.1f}, {100 * dec['hi']:+.1f}) | "
                         f"{pct(v.get('match_main'))} |")
        L.append("")
        c4 = [(m, A[rule][m]["C4"]) for m in A[rule] if "C4" in A[rule][m]]
        if c4:
            L += ["C4 post-revision success (%, 95% CI):", "",
                  "| Method | Turns 2-3 | Turns 2-6 |", "|---|---|---|"]
            L += [f"| {m} | {fmt_ci(v['c4_post_success_3_ci'])} | {fmt_ci(v['c4_post_success_6_ci'])} |"
                  for m, v in sorted(c4, key=lambda mv: (order.index(mv[0]) if mv[0] in order else 99, mv[0]))]
            L.append("")
        c3 = [(m, A[rule][m]["C3"]) for m in A[rule] if "C3" in A[rule][m]]
        if c3:
            L += ["C3 over-application, turns 1-3 vs 4-6: " + "; ".join(
                f"{m} {pct(v['overapp_first_half'])} -> {pct(v['overapp_second_half'])}" for m, v in c3), ""]
    if plot(A, HERE / "turn_accuracy.png"):
        L += ["![Turn accuracy by position](turn_accuracy.png)", ""]
    (HERE / "report.md").write_text("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main()
