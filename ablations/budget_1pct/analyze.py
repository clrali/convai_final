"""Budget curve for WSP on OLMo-2 1B: 0.01% and 0.1% (main runs) vs 1% (this ablation).

    python ablations/budget_1pct/analyze.py      # -> ablations/budget_1pct/report.md, budget_curve.json

For each split and rule: one row per edit attempt (entries changed, L2 norm, per-condition
turn accuracy and dialogue success, mean success over C1-C4), then a per-budget summary
(mean over the two attempts) with the unedited model as the reference line. The 0.01% and
0.1% attempts are read from results/ and artifacts/edits/ (the main pipeline); the 1% ones
from ablations/budget_1pct/.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CONDS = ["C1", "C2", "C3", "C4"]
BUDGETS = [(0.0001, ROOT), (0.001, ROOT), (0.01, HERE)]


def summary(p):
    return json.loads(p.read_text())["summary"] if p.exists() else None


def attempt_dir(base, part, rule, b, a):
    tag = f"wsp_{rule}_b{b:g}_a{a}" if part == "validation" else f"wsp_b{b:g}_a{a}"
    return base / "results" / part / rule / tag / "summary.json"


def row(s, rule):
    s = s[rule]
    out = {c: {"turn_acc": s[c]["turn_acc"], "success": s[c]["success"]} for c in CONDS}
    out["mean_success"] = sum(s[c]["success"] for c in CONDS) / 4
    out["c2_turn_acc"] = s["C2"]["turn_acc"]
    out["c3_overapp"] = s["C3"].get("overapp_rate")
    return out


def main():
    curve = {}
    for part in ("validation", "test"):
        for rule in ("chlorine", "mass"):
            un = summary(ROOT / "results" / part / rule / "unedited" / "summary.json")
            if un is None:
                continue
            entry = {"unedited": row(un, rule), "attempts": []}
            for b, base in BUDGETS:
                for a in (0, 1):
                    s = summary(attempt_dir(base, part, rule, b, a))
                    if s is None:
                        continue
                    meta_p = base / "artifacts" / "edits" / f"wsp_{rule}_b{b:g}_a{a}.json"
                    meta = json.loads(meta_p.read_text()) if meta_p.exists() else {}
                    entry["attempts"].append({"budget": b, "attempt": a, "entries": meta.get("entries"),
                                              "l2": meta.get("l2"), "cost_usd": meta.get("cost_usd"),
                                              **row(s, rule)})
            curve.setdefault(part, {})[rule] = entry
    if not curve:
        sys.exit("no unedited results to compare against")
    (HERE / "budget_curve.json").write_text(json.dumps(curve, indent=2))
    l2s = lambda x: "n/a" if x is None else f"{x:.2f}"  # noqa: E731
    pct = lambda x: "n/a" if x is None else f"{100 * x:.1f}"  # noqa: E731
    L = ["# Ablation: WSP edit budget (OLMo-2 1B)", "",
         "Budget = maximum fraction of the model's weights an edit may change. 0.01% and 0.1% are the",
         "main runs; 1% is this ablation. Same editor (gpt-6.1-sol), 25 probe batches, 2 attempts per rule.", ""]
    for part, rules in curve.items():
        for rule, e in rules.items():
            u = e["unedited"]
            L += [f"## {part} / {rule}", "",
                  "| Budget | Attempt | Entries | L2 | " + " | ".join(f"{c} turn / succ" for c in CONDS)
                  + " | Mean succ | C3 over-app |",
                  "|---|---|---|---|" + "---|" * len(CONDS) + "---|---|",
                  "| unedited | | | | " + " | ".join(f"{pct(u[c]['turn_acc'])} / {pct(u[c]['success'])}" for c in CONDS)
                  + f" | {pct(u['mean_success'])} | {pct(u['c3_overapp'])} |"]
            for t in e["attempts"]:
                L.append(f"| {100 * t['budget']:g}% | a{t['attempt']} | {t['entries'] or 'n/a'} | "
                         f"{l2s(t['l2'])} | "
                         + " | ".join(f"{pct(t[c]['turn_acc'])} / {pct(t[c]['success'])}" for c in CONDS)
                         + f" | {pct(t['mean_success'])} | {pct(t['c3_overapp'])} |")
            L += ["", "Per budget (mean of attempts): " + "; ".join(
                f"{100 * b:g}%: mean succ {pct(sum(t['mean_success'] for t in ts) / len(ts))}, "
                f"C2 turn {pct(sum(t['c2_turn_acc'] for t in ts) / len(ts))}"
                for b, _ in BUDGETS if (ts := [t for t in e["attempts"] if t["budget"] == b]))
                + f" (unedited: mean succ {pct(u['mean_success'])}, C2 turn {pct(u['c2_turn_acc'])})", ""]
    (HERE / "report.md").write_text("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main()
