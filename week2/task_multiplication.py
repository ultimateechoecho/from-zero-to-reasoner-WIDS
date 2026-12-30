"""Exact integer multiplication, with operand size increasing by level."""
import random
import re


def generate(level, n, seed=0):
    if level < 1:
        raise ValueError("level must be >= 1")
    rng = random.Random(f"multiply-{level}-{seed}")
    digits = level + 1
    lo, hi = 10 ** (digits - 1), 10 ** digits - 1
    return [
        {"question": f"What is {a} multiplied by {b}? Give an integer.",
         "answer": a * b}
        for a, b in ((rng.randint(lo, hi), rng.randint(lo, hi)) for _ in range(n))
    ]


def reward(problem, completion):
    found = re.findall(r"<answer>(.*?)</answer>", completion, re.DOTALL)
    if not found:
        return 0.0
    answer = found[-1].strip()
    if not re.fullmatch(r"[+-]?(?:[0-9]+|[0-9]{1,3}(?:,[0-9]{3})+)", answer):
        return 0.0
    try:
        return float(int(answer.replace(",", "")) == problem["answer"])
    except ValueError:
        return 0.0
