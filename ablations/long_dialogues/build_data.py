"""Ablation: 6-turn dialogues. Extends every validation dialogue with three more turns.

    python ablations/long_dialogues/build_data.py      # -> ablations/long_dialogues/data/<rule>_validation_6turn.jsonl

Turns 1-3 are copied verbatim from data/<rule>_validation.jsonl, so the first half of each
6-turn dialogue is byte-identical to the main experiment. Turns 4-6 are new candidate lists
for the same starting molecule, shared by the four conditions of a scenario (paired data):

  C1/C2/C3  a second rel / none / comply cycle in a new shuffled order. Positions 1-3 and
            4-6 therefore hold the same mix of list types, so a drop in accuracy from the
            first half to the second is decay, not a harder list mix.
  C4        three more post-revision lists of the "rev" type (best candidate violates the
            original rule but satisfies the revised one), extending rev1/rev2. Every turn
            after the revision tests whether the revision still holds.

The project name is taken from the existing dialogues (not wspmol.scenarios.EDIT_PROJECTS),
so the 6-turn data stays keyed to the names the LoRA, ROME and WSP edits were made for.
New lists only use dev-split molecules that this scenario has not shown yet.
"""
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

from wspmol import prompts as P  # noqa: E402
from wspmol.molecules import load_library  # noqa: E402
from wspmol.rules import NO_RULE, RULES, revised  # noqa: E402
from wspmol.scenarios import ListSampler, _make_turn, load, save, split_of  # noqa: E402

EXTRA_CYCLE = ["rel", "none", "comply"]
EXTRA_C4 = ["rev3", "rev4", "rev5"]
# The main build retries a fresh start molecule when a list type is hard to fill; here the
# start is fixed, so give the sampler more attempts instead (chlorinated neighbours are rare).
TRIES = 20000


def extend(rule_name, dialogues, lib, log=print):
    rule, new = RULES[rule_name], revised(RULES[rule_name])
    dev_pool = [m for m in lib if split_of(m) == "dev"]
    by_name = {}
    for m in dev_pool:
        by_name.setdefault(m.name, m)
    by_sid = {}
    for d in dialogues:
        by_sid.setdefault(d.scenario_id, []).append(d)
    out, skipped = [], []
    for sid, group in sorted(by_sid.items()):
        start = by_name.get(group[0].start)
        if start is None:
            skipped.append(sid)
            continue
        shown = {start.name} | {n for d in group for t in d.turns for n in t.cand_names}
        rng = random.Random(f"long6-{sid}")
        sampler = ListSampler([m for m in dev_pool if m.name not in shown], rng)
        lists, ok = {}, True
        for key, typ in [(k, k) for k in EXTRA_CYCLE] + [(k, "rev") for k in EXTRA_C4]:
            r = sampler.sample(start, rule, typ, tries=TRIES)
            if r is None:
                ok = False
                break
            lists[key] = r
            # keep the three extra lists of a scenario disjoint from each other too
            sampler = ListSampler([m for m in sampler.pool if m.name not in {c.name for c in r[0]}], rng)
        if not ok:
            skipped.append(sid)
            continue
        sc = {"lists": lists, "start": start, "id_mode": group[0].id_mode}
        order = rng.sample(EXTRA_CYCLE, 3)
        for d in group:
            trng = random.Random(f"long6-{d.dialogue_id}")
            q = lambda: trng.choice(P.QUESTION_TEMPLATES["dev"]).format(start=start.name)  # noqa: E731
            follow = lambda: trng.choice(P.FOLLOWUP_TEMPLATES["dev"])  # noqa: E731
            if d.condition == "C4":
                for key in EXTRA_C4:
                    d.turns.append(_make_turn(sc, key, new, rule, new, follow(), q(),
                                              post_change=True, oracle_rule=new))
            else:
                in_force = NO_RULE if d.condition == "C3" else rule
                memory = None if d.condition == "C3" else rule
                for key in order:
                    t = _make_turn(sc, key, in_force, rule, memory, follow(), q(), oracle_rule=in_force)
                    if d.condition == "C3":
                        t.overapp_eligible = t.gold_old_rule != t.gold_no_rule
                    d.turns.append(t)
            out.append(d)
    if skipped:
        log(f"{rule_name}: skipped {len(skipped)} scenarios (no valid extra lists): {skipped[:5]}")
    return out


def main():
    lib = load_library()
    for rule in ("chlorine", "mass"):
        src = ROOT / "data" / f"{rule}_validation.jsonl"
        dialogues = load(src)
        assert all(len(d.turns) == 3 for d in dialogues), "expected 3-turn source dialogues"
        long = extend(rule, dialogues, lib)
        assert all(len(d.turns) == 6 for d in long)
        dst = HERE / "data" / f"{rule}_validation_6turn.jsonl"
        save(long, dst)
        n_sc = len({d.scenario_id for d in long})
        print(f"{rule}: {n_sc} scenarios x {len({d.condition for d in long})} conditions -> {dst}")


if __name__ == "__main__":
    main()
