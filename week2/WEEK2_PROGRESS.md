# Week 2 implementation status

## Verified

- `completion_logprobs` uses a single causal forward pass, correctly aligns the completion tokens, and retains the gradient graph. A synthetic test passed, including backpropagation.
- Actual Qwen2.5-0.5B-Instruct FP32 CPU test on eight sampled completion tokens: maximum absolute log-probability difference from `generate()` was **0.00010091**, below the starter's 0.001 tolerance.
- The actual LoRA parameter count (rank 16, q/k/v/o projections) was **2,162,688 trainable of 496,195,456 total (0.4359%)**.
- Tokenization and sampling at temperatures 0, 0.3 and 0.7 were observed locally. A longer number split into individual digits; "strwaberry" tokenized differently from "strawberry". The 0.3 and 0.7 completions answered 17 + 25 correctly but omitted answer tags.
- Three candidates implement deterministic problem generation, increasing difficulty, and strict tagged-answer reward checks. All passed basic tests at levels 1, 2 and 3.

## Still pending

The CPU evaluation was attempted with 50 problems × 4 samples per task, BF16 for throughput, batch 25 and a 128-token limit. It was stopped because even the first batch did not finish in eight minutes. No complete scorecards or accuracy statistics were obtained. No final task has been selected.

Use `run_week2.ipynb` on a Colab T4 GPU, or run the following from this directory:

```bash
pip install torch transformers==4.51.3 peft==0.15.2 accelerate
python run_week2.py --levels 1 2
```

This invokes the original scorecard on each candidate, with 50 problems × 4 completions at each of two levels (1,200 completions), temperature 1 and a 300-token limit. It saves the real JSON records and produces a data-derived draft of RESULTS.md. Review at least ten completions per task and confirm the final choice before tagging and communicating it to the group. Do not treat this progress note as the final results submission.
