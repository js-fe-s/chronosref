# Pre-specification: condition-matched PCA (written 2026-11-29 20:20 EST, before implementation or any run)

**Hypothesis.** Learning the healthy subspace only from condition-matched healthy references combines
the in-distribution strength of PCA reconstruction with the shift robustness of condition matching.

**Method (fixed; no variants will be tried).**
1. For each execution to score (calibration or test), retrieve the K = 20 most similar healthy
   executions from the pool using the same context similarity S as ChronosRef
   (Bosch: machine, process, period with the existing weights; NASA: material, condition).
2. Standardize features with the mean and standard deviation of the whole healthy pool (as for the
   global PCA baseline).
3. Fit PCA on the K flattened, standardized references, keeping the smallest number of components that
   explains 95% of their variance (at most K - 1).
4. Score = mean squared reconstruction error of the execution. Threshold = 95% quantile of the scores
   of the healthy calibration executions (5% target false-alarm rate), as for all other methods.

**Evaluation (fixed).** Exactly the existing protocols, splits, seeds (0-4), and metrics: Bosch random
5-fold, past-only, new period (chronological), new machine (LOMO); NASA leave-one-case-out.

**Reporting commitment.** Results are reported in the paper as obtained, whether or not the method
outperforms global PCA or ChronosRef. No hyperparameter (K, variance threshold, standardization) will be
changed after seeing results.
