"""Predict the weekday after an offset; larger offsets at higher levels."""
import random
import re

DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


def generate(level, n, seed=0):
    if level < 1:
        raise ValueError("level must be >= 1")
    rng = random.Random(f"weekday-{level}-{seed}")
    lo, hi = 10 ** level, 10 ** (level + 1) - 1
    problems = []
    for _ in range(n):
        start = rng.randrange(7)
        offset = rng.randint(lo, hi)
        problems.append({
            "question": f"Today is {DAYS[start]}. What day of the week will it be exactly {offset} days from today? Give the weekday name.",
            "answer": DAYS[(start + offset) % 7],
        })
    return problems


def reward(problem, completion):
    found = re.findall(r"<answer>(.*?)</answer>", completion, re.DOTALL)
    if not found:
        return 0.0
    return float(found[-1].strip().casefold() == problem["answer"].casefold())
