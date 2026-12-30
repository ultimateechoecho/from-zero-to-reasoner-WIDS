# Week 2: Language models as policies

## Base-model scorecards

Model: Qwen2.5-0.5B-Instruct, before any training. Each row represents 50 deterministically generated problems, four sampled completions per problem (200 completions), temperature 1.0, max 300 new tokens, batch 8, seed 0, FP16. Accuracy requires the correct answer in complete `<answer>...</answer>` tags.

| Candidate | Level | Base accuracy | Mixed groups | Mean completion tokens | Truncated |
|---|---:|---:|---:|---:|---:|
| Multiplication | 1 | 13.5% | 38.0% | 86.7 | 4.5% |
| Multiplication | 2 | 2.0% | 6.0% | 108.0 | 11.0% |
| Weekday calculation | 1 | 5.5% | 18.0% | 197.1 | 19.5% |
| Weekday calculation | 2 | 3.5% | 12.0% | 230.4 | 31.5% |
| Median | 1 | 8.5% | 28.0% | 145.2 | 5.0% |
| Median | 2 | 5.5% | 20.0% | 159.1 | 9.5% |

Total: 1,200 completions. The scorecard JSON files preserve the aggregate statistics and the first 40 completions per row (240 saved samples in total).

## Failure analysis

After inspecting at least 12 Level 1 completions per candidate, both computation and output formatting were identified as problems:

- Multiplication: for 71 × 55, the model produced the correct 3905 with tags in one completion, the correct result without complete tags in another, and incorrect products 3985 and 3535 in others. It also used incorrect place-value decomposition and sometimes generated unfinished reasoning.
- Weekday: for Sunday + 70 days, the model calculated a remainder of zero but then returned Saturday; other completions rambled or failed to supply tags. This task had the longest generations and the highest truncation rate.
- Median: for the list [46, 15, 25, 83, 22], some completions incorrectly sorted the numbers, one returned 22 rather than 25, and another correctly stated 25 but omitted the tags. Some completions asked for numbers already present in the question.

A closer review of all 40 saved multiplication Level 1 completions found six strictly correct tagged answers and 12 additional completions that contained an unambiguous correct product but lacked complete tags (including one with a correct equation followed by prose). Thus 18/40 (45%) showed the correct product in this small saved subset, versus 6/40 (15%) under the strict reward. The other 22 did not show an unambiguous correct result, including three truncated completions. This is a diagnostic sample, not a format-relaxed accuracy estimate for all 200 completions.

## Selected task: Multiplication

Multiplication is the best-supported candidate of the three. Its strict Level 1 accuracy of 13.5% falls within the target 5–60% range, and 38% of groups (19/50) contain both successful and unsuccessful completions, the highest of the three candidates. Its short average completion length and low truncation rate are also favorable for training within the available compute budget. The sample review confirms that the model makes real arithmetic errors, rather than merely missing tags. Higher difficulty produces substantially lower accuracy, so two-digit multiplication is the starting level; three-digit multiplication can be introduced later once the policy improves.

Missing answer tags are nevertheless a substantial confound. The original strict reward and prompt have been kept unchanged for reproducibility. Before training, I would test a clearer output-format instruction and rerun the baseline to separate format learning from arithmetic improvement. The strict scorecard numbers above do not measure arithmetic ability alone. Task selection should also be confirmed against the group's existing choices.

## Language-model checks

- The full Colab log-probability check passed: maximum absolute difference from `generate()` was 0.01219 (FP16 tolerance 0.1).
- LoRA rank 16 on q/k/v/o projections trains 2,162,688 of 496,195,456 parameters (0.4359%).
- The tokenizer splits long integers into individual digit tokens; changing the spelling of "strawberry" changes its token boundaries.
- At higher sampling temperatures, the same addition prompt produced wrong answers, incomplete responses or incoherent text instead of a consistent tagged answer.

Reproduce using `python run_week2.py --levels 1 2` on a GPU. The submitted raw scorecard summaries use the same settings described above.
