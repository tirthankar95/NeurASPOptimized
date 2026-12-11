# NeurASP

Implementation of [NeurASP: Embracing Neural Networks into Answer Set Programming](https://www.ijcai.org/proceedings/2020/0243.pdf).

## Introduction

NeurASP extends Answer Set Programming (ASP) with neural predicates. Neural network outputs are treated as probabilistic facts, enabling a combined neuro-symbolic pipeline.

This repository demonstrates:
1. how symbolic rules improve downstream reasoning when combined with neural perception;
2. how neural models can be trained with semantic constraints, not only labeled supervision.

## Quick Start

Run these from the project root:
List of tasks that have been integrated with our code.

```bash
python3 -m examples.mnistAdd.train --accStep 4 --val
python3 -m examples.add2x2.train
python3 -m examples.member3.train --accStep 4 --val
python3 -m examples.member5.train
python3 -m examples.card_arithmetic.train --image_dir examples/card_arithmetic/data
python3 -m examples.card_arithmetic.train --image_dir examples/card_arithmetic/data --variant sum_3
python3 -m examples.card_arithmetic.train --image_dir examples/card_arithmetic/data --variant sum_4
```

### Training Options

- `--accStep N`: Controls how frequently accuracies are computed and printed during training. If N=0 (default), no intermediate accuracy testing occurs. If N>0, accuracy is tested at steps N, 2N, 4N, etc. (the step size doubles after each checkpoint). This applies to both the **downstream task** (symbolic reasoning) and the **latent task** (neural network predictions).

- `--val`: When enabled, uses a validation dataset for accuracy testing during training. If not specified, the training set is used instead (slower). When `--val` is used, GPU is automatically enabled. The validation set is derived from the first 10% of the training data. Accuracy metrics are computed for:
  - **Downstream accuracy**: end-to-end accuracy of the combined neuro-symbolic system
  - **Neural network accuracy**: accuracy of individual neural network components (latent task)

- `--gradientType {semantic|log_like|log_entropy}`: Specifies the gradient computation method for learning the semantic component (default: `semantic`).
  - `semantic`: Uses the semantic/structured gradient method. Properly weights gradients by model probabilities.
  - `log_like`: Uses the log-likelihood gradient method. Suitable when maximizing likelihood of observed stable models.
  - `log_entropy`: Uses the log-entropy gradient method (currently a placeholder).
  
  Example: `python3 -m examples.member3.train --accStep 4 --val --gradientType log_like`

## Debugging

If debugpy port 5678 is already occupied:

```bash
kill -9 $(lsof -t -i:5678)
```

Start training under debugpy:

```bash
python3 -m debugpy --listen 5678 --wait-for-client -m examples.mnistAdd.train
python3 -m debugpy --listen 5678 --wait-for-client -m examples.add2x2.train
python3 -m debugpy --listen 5678 --wait-for-client -m examples.member3.train
python3 -m debugpy --listen 5678 --wait-for-client -m examples.member5.train
python3 -m debugpy --listen 5678 --wait-for-client -m examples.card_arithmetic.train --image_dir examples/card_arithmetic/data
python3 -m debugpy --listen 5678 --wait-for-client -m examples.card_arithmetic.train --image_dir examples/card_arithmetic/data --variant sum_3
python3 -m debugpy --listen 5678 --wait-for-client -m examples.card_arithmetic.train --image_dir examples/card_arithmetic/data --variant sum_4
```

## Installation

1. Install Anaconda (or Miniconda):
   https://docs.conda.io/projects/conda/en/latest/user-guide/install/index.html
2. Clone the repository:

```bash
git clone https://github.com/azreasoners/NeurASP
cd NeurASP
```

3. Create and activate an environment, then install core dependencies:

```bash
conda create --name neurasp python=3.9
conda activate neurasp
conda install -c potassco clingo=5.5 tqdm
```

4. Install PyTorch following the official selector:
   https://pytorch.org/get-started/locally/

Example (Linux + CUDA 10.2; PyTorch 1.12.0 tested in this project):

```bash
conda install pytorch torchvision torchaudio cudatoolkit=10.2 -c pytorch
```

## Example Suite

This repository provides 3 inference examples and 10 learning examples. Each example folder contains task-specific notes.

### Inference Examples

- [Sudoku](https://github.com/azreasoners/NeurASP/tree/master/examples/sudoku)
- [Offset Sudoku](https://github.com/azreasoners/NeurASP/tree/master/examples/offset_sudoku)
- [Toy-car](https://github.com/azreasoners/NeurASP/tree/master/examples/toycar)

### Learning Examples

- [MNIST Addition](https://github.com/azreasoners/NeurASP/tree/master/examples/mnistAdd)
- [Shortest Path](https://github.com/azreasoners/NeurASP/tree/master/examples/shortest_path)
- [Sudoku Solving](https://github.com/azreasoners/NeurASP/tree/master/examples/solvingSudoku_70k)
- [Top-k](https://github.com/azreasoners/NeurASP/tree/master/examples/top_k)
- [Most Reliable Path](https://github.com/azreasoners/NeurASP/tree/master/examples/most_reliable_path)
- NeuroLog tasks: [add2x2](https://github.com/azreasoners/NeurASP/tree/master/examples/add2x2), [apply2x2](https://github.com/azreasoners/NeurASP/tree/master/examples/apply2x2), [member3](https://github.com/azreasoners/NeurASP/tree/master/examples/member3), [member5](https://github.com/azreasoners/NeurASP/tree/master/examples/member5)
- [Card arithmetic](https://github.com/azreasoners/NeurASP/tree/master/examples/card_arithmetic)

### Mathematical Model & Threshold Formulations
Logic for selecting threshold.

https://docs.google.com/document/d/1u8D9VESAszX4uDLvW1f3sT5cIj83nsb5umEKppLasrk/edit?usp=sharing


## Citation

Please cite the original NeurASP paper:

```bibtex
@inproceedings{ijcai2020p243,
  title     = {NeurASP: Embracing Neural Networks into Answer Set Programming},
  author    = {Yang, Zhun and Ishay, Adam and Lee, Joohyung},
  booktitle = {Proceedings of the Twenty-Ninth International Joint Conference on
               Artificial Intelligence, {IJCAI-20}},
  publisher = {International Joint Conferences on Artificial Intelligence Organization},
  editor    = {Christian Bessiere},
  pages     = {1755--1762},
  year      = {2020},
  month     = {7},
  note      = {Main track},
  doi       = {10.24963/ijcai.2020/243},
  url       = {https://doi.org/10.24963/ijcai.2020/243},
}
```

For the follow-up paper on vectorization, caching, and card arithmetic:

```bibtex
@article{rader2026accelerating_neurasp,
  title   = {Accelerating NeurASP with Vectorization and Caching},
  DOI     = {10.1017/S1471068426100611},
  journal = {Theory and Practice of Logic Programming},
  author  = {Rader, Alexander Philipp and Russo, Alessandra},
  year    = {2026},
  pages   = {1-16}
}
```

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
# ASP programs and output constraints


## Task description

NeurASP trains a neural network from **output labels only**. The training data never gives the digit
in each image. Instead, each example gives a label about the output, and an ASP program states how that
output follows from the digits. The network learns to read digits so that the program's answers match
the labels.

The three tasks below all use MNIST digit images:

- **mnistAdd:** each example is two digit images and the sum of their digits. The network learns to
  recognise digits from the sums alone.
- **member3:** each example is three digit images, a query digit `d`, and a label saying whether `d`
  is one of the three digits. The network learns to read digits so that this membership answer is
  consistent.
- **member5:** the same as member3, with five digit images.

Each task has three parts:

- **Background program** (`dprogram`): the fixed ASP rules, plus the neural network declaration `nn(...)`.
  It is the same for every training example.
- **Observation** (`obs`): a constraint built from the output label of one training example.
  It differs for each example.
- **Input**: the MNIST images of that example, which the neural network reads.

---

## 1. mnistAdd

Source: `examples/mnistAdd/train.py` (program), `examples/mnistAdd/dataGen.py` (observation).

### Background program

```prolog
img(i1). img(i2).
addition(A,B,N) :- digit(0,A,N1), digit(0,B,N2), N=N1+N2.
nn(digit(1,X), [0,1,2,3,4,5,6,7,8,9]) :- img(X).
```

The network reads two images, `i1` and `i2`, and predicts a digit for each.
`addition(A,B,N)` holds when `A + B = N`.

### Output constraint (per example)

```prolog
:- not addition(i1, i2, {l}).
```

**`{l}` is the output label: the sum of the two digits.**
The constraint says the digits read from `i1` and `i2` must add up to `l`.

Example: label `12` gives `:- not addition(i1, i2, 12).`

---

## 2. member3

Source: `examples/member3/train.py` (program), `examples/member3/dataGen.py` (observation).

### Background program

```prolog
nn(digit(3,i), [0,1,2,3,4,5,6,7,8,9]).
member(D,0) :-  digit(0,i,N1), digit(1,i,N2), digit(2,i,N3),
                check(D), D!=N1, D!=N2, D!=N3.
member(D,1) :-  check(D), not member(D,0).
```

The network reads three images, `i`, and predicts a digit for each.
`member(D,1)` holds when the query digit `D` is one of the three predicted digits.
`member(D,0)` holds when `D` differs from all three.

### Output constraint (per example)

```prolog
:- not member({d},{l}).
check({d}).
```

- **`{d}`** is the query digit. It is used as `check(d)` to ask about that digit.
- **`{l}`** is the output label: `1` means the query digit is among the three digits in the images, and `0` means it is not.

The constraint says `member(d, l)` must hold.

Example: `d = 4`, `l = 1` gives:

```prolog
:- not member(4,1).
check(4).
```

---

## 3. member5

Source: `examples/member5/train.py` (program), `examples/member5/dataGen.py` (observation).

### Background program

```prolog
nn(digit(5,i), [0,1,2,3,4,5,6,7,8,9]).
member(D,0) :- digit(0,i,N1), digit(1,i,N2), digit(2,i,N3), digit(3,i,N4), digit(4,i,N5),
               check(D), D!=N1, D!=N2, D!=N3, D!=N4, D!=N5.
member(D,1) :- check(D), not member(D,0).
```

Same idea as member3, with five images and five predicted digits.

### Output constraint (per example)

```prolog
:- not member({d},{l}).
check({d}).
```

- **`{d}`** is the query digit.
- **`{l}`** is the output label: `1` means the query digit is among the five predicted digits, and `0` means it is not.

Example: `d = 7`, `l = 0` gives:

```prolog
:- not member(7,0).
check(7).
```

---

## Summary

| Task     | Images per example | Output label `{l}` meaning          | Output constraint                          |
|----------|--------------------|-------------------------------------|--------------------------------------------|
| mnistAdd | 2                  | sum of the two digits               | `:- not addition(i1, i2, {l}).`            |
| member3  | 3                  | 1 = query digit is in the list, 0 = not | `:- not member({d},{l}).` + `check({d}).` |
| member5  | 5                  | 1 = query digit is in the list, 0 = not | `:- not member({d},{l}).` + `check({d}).` |
