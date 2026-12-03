# QA: `learn` in `neurasp.py`

## Question

Consider the signature:

```python
def learn(self, dataset, epoch, lossFunc='semantic', method='exact', lr=0.01, opt=False, storeSM=True, accStep=0,
        bar=False, seed='unknown', valDataset=None, task='unknown', gradientType='semantic'):
```

1. If `lossFunc` is not `'semantic'`, does it mean we use cross entropy loss on all solutions of stable models individually, or is it some other kind of loss function, with direct labels involved?
2. If `method` is not `'exact'`, what does sampling do? Does it use some of the stable models to update the gradient instead of all of them?

## Answer

### 1. Non-semantic `lossFunc`: direct supervised loss on latent labels

When `lossFunc != 'semantic'`, the observation (constraints) is never used for training. The code at `neurasp.py:401-410` does this:

- For each neural net `m`, it takes the labels stored in the dataset for the latent (hidden) atoms. Each example is a tuple `(input, {m: labels})`, read at `neurasp.py:307-316`.
- It computes a standard loss between the network's output and those labels. `'cross'` uses `NLLLoss(log(output), label)`. Any other value must be a PyTorch-style callable `lossFunc(output, label)`.
- It sums these losses and calls `backward()`.

So it is fully supervised learning of the hidden variables, using ground-truth labels. Stable models are not enumerated, and the loss is not computed over them. The constraints in `obs` only matter for `'semantic'`.

### 2. `method='sampling'`: Monte Carlo over probabilistic choices

`method` only matters when `storeSM=False`. In the default `storeSM=True` case, the code takes the cached-or-computed stable models for each observation (`neurasp.py:357-366`), and `method` is ignored. So with default arguments, `method='sampling'` has no effect.

When `storeSM=False` and `method='sampling'`, the code calls `sample_obs(obs, num=10)` (`neurasp.py:376-378`, implemented at `mvpp.py:471`). That function:

- Draws a truth value for each probabilistic fact from its current probability.
- Adds those draws as facts to the ASP program together with the observation.
- Runs clingo. If the program is satisfiable, it keeps the answer sets. It repeats until at least `num` models are collected.

Then `mvppLearn` computes the gradient from those sampled models instead of from all stable models. This is rejection sampling from the prior, filtered by the observation. Consequences:

- If the observation is unlikely under the current probabilities, the loop can take a long time. If it has probability zero, it never ends.
- The gradient is a noisy estimate of the exact one. Sampled models can repeat, and each clingo call can return more than `num` models, so the count is not exact.

Also, the `else` branch for an invalid `method` (`neurasp.py:379-380`) uses `print` with unformatted `%s` arguments and does not raise. Execution then continues with `gradients` undefined or stale, so the failure is silent or fails later with a confusing error.
