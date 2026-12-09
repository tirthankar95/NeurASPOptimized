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
