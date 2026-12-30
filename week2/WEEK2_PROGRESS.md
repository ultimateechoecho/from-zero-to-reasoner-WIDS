# Week 2 implementation status

The Week 2 code and all six GPU scorecards are now complete. See [RESULTS.md](RESULTS.md) for the measured results, sample inspection, and selected task (multiplication). The full Colab log is in `lm_basics_run.txt`.

The initial CPU evaluation was stopped due to runtime; the subsequent Colab FP16 evaluation supplied all six completed scorecards. The original CPU log-probability sanity check also passed (eight tokens, maximum difference 0.00010091; tolerance 0.001). The submitted report uses the actual full Colab run.

To reproduce: open `run_week2.ipynb` in Colab with a T4 GPU, or run `python run_week2.py --levels 1 2` after installing the dependencies. The benchmark used 50 problems and four samples per task per level, temperature 1.0, max 300 new tokens, batch 8 and seed 0.

The final task choice needs to be shared in the project group to avoid duplicate setups.
