"""Report saved-rule prompting validation accuracy without blocking later stages."""
import json

from common import RESULTS

for rule in ["chlorine", "mass"]:
    p = RESULTS / "validation" / rule / "prompting" / "summary.json"
    if not p.exists():
        continue
    s = json.load(open(p))["summary"][rule]
    acc = sum(v["turn_acc"] for v in s.values()) / len(s)
    print(f"{rule}: prompting dev turn accuracy = {100 * acc:.1f}%")
    if acc < 0.70:
        print("  Below 70% turn accuracy; continuing to subsequent stages.")
