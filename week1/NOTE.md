# Week 1: REINFORCE with a Learned Baseline

I implemented REINFORCE with a learned value function
V(s) on the CartPole-v1 environment and compared it
against the original implementation using three random
seeds (0, 1, 2), with 500 training episodes per seed.

## Experimental Results

| Metric | Vanilla | Learned Baseline |
|---|---:|---:|
| Overall mean | 180.04 | 365.14 |
| Last 50 episodes mean | 226.97 | 450.96 |

The learned baseline improved the overall mean episode
length by 102.8% and the final mean episode length by
98.7%. It generally reached higher rewards earlier and
showed more consistent performance across seeds.

Although both methods achieved the maximum episode
length of 500, vanilla REINFORCE showed significant
performance degradation, particularly for seed 2,
whose final 50-episode mean dropped to 9.40.

## Why the Baseline Helps

The advantage is calculated as:

$$A_t = G_t - V(s_t)$$

The value network is trained using mean squared error
between the predicted state values and observed returns.

Subtracting a state-dependent baseline can reduce the
variance of policy gradient estimates without introducing
bias into the standard policy gradient estimator, since
the baseline is independent of the sampled action:

$$
\sum_a \pi_\theta(a|s)V(s)
\nabla_\theta \log \pi_\theta(a|s) = 0
$$

This can lead to more reliable policy updates.

The results suggest that the learned baseline improves
learning speed and consistency. However, only three
seeds were tested, and the vanilla implementation uses
return normalization, so the comparison does not isolate
the effect of the learned baseline alone.
