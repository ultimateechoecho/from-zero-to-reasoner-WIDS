"""Find the middle value of a list of distinct integers."""
import random
import re


def generate(level, n, seed=0):
    if level < 1:
        raise ValueError("level must be >= 1")
    rng = random.Random(f"median-{level}-{seed}")
    count = 2 * level + 3
    problems = []
    for _ in range(n):
        values = rng.sample(range(10, 100 + 10 * level), count)
        problems.append({
            "question": f"What is the median of these {count} numbers: {', '.join(map(str, values))}? Give an integer.",
            "answer": sorted(values)[count // 2],
        })
    return problems


def reward(problem, completion):
    found = re.findall(r"<answer>(.*?)</answer>", completion, re.DOTALL)
    if not found:
        return 0.0
    answer = found[-1].strip()
    if not re.fullmatch(r"[+-]?[0-9]+", answer):
        return 0.0
    try:
        return float(int(answer) == problem["answer"])
    except ValueError:
        return 0.0
