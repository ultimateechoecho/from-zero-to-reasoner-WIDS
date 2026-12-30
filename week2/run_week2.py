"""Run all three Week 2 scorecards and produce a results draft from real data.

Example (GPU):
    python run_week2.py --levels 1 2
CPU-only (slower, optional BF16 on supported hardware):
    python run_week2.py --cpu-bf16 --batch 25 --max-new-tokens 128
"""
import argparse
import json
import pathlib
import re
import subprocess
import sys
from collections import Counter

TASKS = ("multiplication", "weekday", "median")
ROOT = pathlib.Path(__file__).resolve().parent


def inspect_samples(data):
    counts = Counter()
    examples = []
    for row in data["samples"]:
        if row["reward"] >= 0.999:
            counts["correct"] += 1
        elif not re.findall(r"<answer>(.*?)</answer>", row["completion"], re.DOTALL):
            counts["missing_tags"] += 1
        else:
            counts["incorrect_tagged"] += 1
        if row["truncated"]:
            counts["truncated"] += 1
        if row["reward"] < 0.999 and len(examples) < 2:
            excerpt = " ".join(row["completion"].split())[:250]
            examples.append(f"- {row['question']} Expected: {row['answer']}. Sample: {excerpt}")
    return counts, examples


def make_report(cards):
    lines = [
        "# Week 2: Language models as policies", "",
        "The following measurements come from the base Qwen2.5-0.5B-Instruct model before training.",
        "", "| Task | Level | Problems × samples | Base accuracy | Mixed groups | Mean tokens | Truncated |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for d in cards:
        lines.append(f"| {d['task']} | {d['level']} | {d['n']} × {d['k']} | "
                     f"{d['accuracy']:.1%} | {d['groups_mixed']:.1%} | "
                     f"{d['mean_tokens']:.1f} | {d['truncated']:.1%} |")
    lines += ["", "## Sample inspection", ""]
    eligible = []
    for d in cards:
        cnt, examples = inspect_samples(d)
        failures = cnt["missing_tags"] + cnt["incorrect_tagged"]
        lines += [
            f"### {d['task']} — level {d['level']}",
            f"Of {len(d['samples'])} saved samples: {cnt['correct']} correct, "
            f"{cnt['missing_tags']} without a complete answer tag, "
            f"{cnt['incorrect_tagged']} with a tagged but incorrect answer "
            f"(including malformed answers). {cnt['truncated']} were truncated.",
            *examples, "",
        ]
        if (d["level"] == 1 and 0.05 <= d["accuracy"] <= 0.60
                and d["groups_mixed"] > 0 and (not failures or cnt["incorrect_tagged"] >= cnt["missing_tags"])):
            eligible.append(d)
    lines += ["## Task selection", ""]
    if eligible:
        chosen = max(eligible, key=lambda d: d["groups_mixed"])
        lines += [
            f"Provisional choice: **{chosen['task']}**.",
            f"It had {chosen['accuracy']:.1%} base accuracy and {chosen['groups_mixed']:.1%} mixed groups at level 1.",
            "It meets the target accuracy range and has the highest mixed-group rate among candidates "
            "whose saved failures were not dominated by missing tags. Mixed rewards provide a useful GRPO learning signal.",
            "Review at least ten completions per task before confirming the choice and communicating it to the group.",
        ]
    else:
        lines += [
            "No candidate met the automatic screening criteria. Review the saved completions and adjust "
            "difficulty or formatting before selecting a task.",
        ]
    lines += ["", "## Reproducibility", ""]
    for d in cards:
        lines.append(f"- {d['task']}, level {d['level']}: model {d['model']}, "
                     f"temperature {d['temperature']}, max new tokens {d['max_new_tokens']}, "
                     f"batch {d.get('batch', 'not recorded')}, seed {d.get('seed', 0)}, "
                     f"precision {d.get('dtype', 'not recorded')}.")
    lines += ["", "This report is a data-derived draft; the final task choice and personal interpretation require review.", ""]
    (ROOT / "RESULTS.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    import os
    import torch
    import scorecard
    from lm_basics import load

    ap = argparse.ArgumentParser()
    ap.add_argument("--levels", nargs="+", type=int, default=[1])
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--max-new-tokens", type=int, default=300)
    ap.add_argument("--cpu-bf16", action="store_true")
    ap.add_argument("--skip-basics", action="store_true")
    args = ap.parse_args()
    if 1 not in args.levels or args.n < 50 or args.k < 4 or args.batch < 1:
        ap.error("Week 2 requires level 1, at least 50 problems, 4 samples, and a positive batch")
    os.chdir(ROOT)
    if not args.skip_basics:
        with open("lm_basics_run.txt", "w", encoding="utf-8") as log:
            subprocess.run([sys.executable, "lm_basics.py", "--lora"], stdout=log,
                           stderr=subprocess.STDOUT, check=True)
    tok, model = load()
    if args.cpu_bf16 and model.device.type == "cpu":
        model = model.to(dtype=torch.bfloat16).eval()
    scorecard.load = lambda model_name: (tok, model)
    cards = []
    old_argv = sys.argv[:]
    try:
        for name in TASKS:
            for level in args.levels:
                sys.argv = [
                    "scorecard.py", "--task", f"task_{name}.py", "--level", str(level),
                    "--n", str(args.n), "--k", str(args.k), "--batch", str(args.batch),
                    "--max-new-tokens", str(args.max_new_tokens),
                ]
                scorecard.main()
                path = ROOT / f"scorecard_task_{name}_L{level}.json"
                data = json.loads(path.read_text())
                data.update(dtype=str(model.dtype), batch=args.batch, seed=0)
                path.write_text(json.dumps(data, indent=1), encoding="utf-8")
                cards.append(data)
    finally:
        sys.argv = old_argv
    make_report(cards)
    print("Wrote RESULTS.md using measured scorecards.")


if __name__ == "__main__":
    main()
