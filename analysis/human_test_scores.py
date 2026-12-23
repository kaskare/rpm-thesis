#!/usr/bin/env python3
"""Score the human test on I-RAVEN-IQ v2.1 (page and key: `data_prep/build_human_test.py`). Standard library only.

Save every participant's result code as one text file in `experiments/human_test/results/` (git-ignored) and run

    python3 analysis/human_test_scores.py

It prints a line per person, the accuracy per rule type with a 95% interval (Wilson), and the published puzzles next to the
students of Matzen et al. (2010). The intervals treat all answers as independent, so with few people they are too narrow.
"""
import argparse
import collections
import glob
import json
import os
import statistics

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def wilson(k, n, z=1.96):
    p, d = k / n, 1 + z * z / n
    mid, half = (p + z * z / (2 * n)) / d, z * ((p * (1 - p) + z * z / (4 * n)) / n) ** 0.5 / d
    return 100 * (mid - half), 100 * (mid + half)


def load(folder, version):
    people = {}
    for path in sorted(glob.glob(os.path.join(folder, "*"))):
        name = os.path.basename(path)
        try:
            with open(path, encoding="utf-8-sig") as f:
                text = f.read()
            d = json.loads(text[text.index("{"):text.rindex("}") + 1])
            if d["test"] != "pattern-puzzles":
                raise ValueError("another test")
        except (ValueError, KeyError, OSError) as e:
            print(f"skipped {name}: not a result code ({e})")
            continue
        if d["version"] != version:
            print(f"skipped {name}: made with version {d['version']} of the test, the key is for {version}")
        elif d["person"] in people:
            print(f"skipped {name}: the same person as {people[d['person']]['file']}")
        else:
            people[d["person"]] = dict(d, file=name)
    return people


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--results", default=os.path.join(ROOT, "experiments", "human_test", "results"))
    ap.add_argument("--key", default=os.path.join(ROOT, "docs", "human_test", "key.json"))
    args = ap.parse_args()
    with open(args.key) as f:
        key = json.load(f)
    puzzles = key["puzzles"]
    people = load(args.results, key["version"])
    if not people:
        print(f"No results in {args.results}")
        return

    rows = collections.defaultdict(list)  # rule type -> (right, answer, seconds)
    print(f"\n{'person':10s} {'form':4s} {'v2.1':>7s} {'published':>9s} {'minutes':>7s} {'no idea':>7s} {'no time':>7s}  background")
    for d in people.values():
        score = {True: [0, 0], False: [0, 0]}
        for pid, given, ms in d["items"]:
            q = puzzles[pid]
            new, right = pid.startswith("n"), given == q["answer"]
            score[new][0] += right
            score[new][1] += 1
            rows[new, q["rule_type"]].append((right, given, ms / 1000))
        about, given = d.get("about", {}), [g for _, g, _ in d["items"]]
        minutes = sum(ms for _, _, ms in d["items"]) / 60000
        print(f"{d['person']:10s} {d['form']:4s} {score[True][0]:>3d}/{score[True][1]:<3d} {score[False][0]:>5d}/{score[False][1]:<3d} "
              f"{minutes:7.1f} {given.count(0):7d} {given.count(-1):7d}  " + ", ".join(v for k, v in about.items() if v and k != "note"))

    def line(name, r, extra=""):
        k, n = sum(x[0] for x in r), len(r)
        lo, hi = wilson(k, n)
        print(f"  {name:26s} {100 * k / n:4.0f}%  ({lo:3.0f} to {hi:3.0f})  n={n:<4d} no idea {100 * sum(x[1] == 0 for x in r) / n:3.0f}%  "
              f"median {statistics.median(x[2] for x in r):3.0f} s{extra}")

    print(f"\nv2.1 by rule type, {len(people)} people, guessing gives 12.5%")
    new = {t: r for (is_new, t), r in rows.items() if is_new}
    for t in sorted(new, key=lambda t: -sum(x[0] for x in new[t]) / len(new[t])):
        line(t, new[t])
    if new:
        line("all v2.1 puzzles", [x for r in new.values() for x in r])
    print("\nPublished puzzles, next to the students of Matzen et al. (2010)")
    for (is_new, t), r in sorted(rows.items(), key=str):
        if not is_new:
            share = next(q["students_this_type"] for q in puzzles.values() if q["rule_type"] == t)
            line(t, r, f"   students {100 * share:.0f}%")
    notes = [(d["person"], d["about"]["note"]) for d in people.values() if d.get("about", {}).get("note")]
    if notes:
        print("\nComments")
        for p, n in notes:
            print(f"  {p}: {n}")


if __name__ == "__main__":
    main()
