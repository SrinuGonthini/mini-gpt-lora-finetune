# mini-gpt-lora-finetune

A learning project in two parts: build a small GPT language model from scratch in PyTorch, then fine-tune an open pretrained model with LoRA on a custom question-answer dataset. The work starts from first principles, with a hand-written autograd engine, so every later step (training loops, attention, LoRA) rests on a clear understanding of backpropagation.

## Status

| Phase | What | Target dates | State |
|---|---|---|---|
| 1 | Autograd engine (micrograd) + MLP | Dec 10-12 | Done |
| 2 | PyTorch classifier, training loops, language-model basics | Dec 14-18 | Planned |
| 3 | Attention and Mini-GPT from scratch | Dec 19-23 | Planned |
| 4 | LoRA fine-tune + evaluation | Dec 24-30 | Planned |

## Repository layout

```
micrograd/
  value.py   # Value class: scalar autograd engine
  nn.py      # Neuron, Layer, MLP built on Value
  tests.py   # 7 tests: gradients, accumulation, stability, PyTorch cross-check, training
```

## Phase 1: Autograd engine

**What I built**
- `value.py` defines a `Value` object that stores a number, its gradient, and the operations that produced it. It supports `+`, `-`, `*`, `/`, `**`, `exp` and `tanh`, including reflected forms such as `10 - x` and `8 / x`.
- `backward()` orders the computation graph with a topological sort, then applies the chain rule from the output back to every input.
- `nn.py` builds `Neuron`, `Layer` and `MLP` on top of `Value`.
- The training loop follows five steps: forward pass, loss computation, zero the gradients, backward pass, weight update.

**How to run**

```bash
pip install torch        # needed only for the PyTorch cross-check test
python micrograd/tests.py
```

All seven tests print `passed`. If PyTorch is not installed, the cross-check test is skipped.

**Results**

Gradients for the neuron `o = tanh(x1*w1 + x2*w2 + b)` with `x1 = 2, w1 = -3, x2 = 0, w2 = 1, b = 6.8813735870195432`:

| Value | My engine | PyTorch | Hand-derived |
|---|---|---|---|
| o | 0.7071067811865477 | 0.7071067811865476 | 0.70710678 |
| dx1 | -1.5 | -1.4999999999999996 | -1.5 |
| dx2 | 0.5 | 0.4999999999999999 | 0.5 |
| dw1 | 1.0 | 0.9999999999999998 | 1.0 |
| dw2 | 0.0 | 0.0 | 0.0 |
| db | 0.5 | 0.4999999999999999 | 0.5 |

The three columns agree to within floating-point rounding.

Training an `MLP(3, [4, 4, 1])` (41 parameters) on 4 examples with learning rate 0.05 and random seed 42: the loss fell from 5.23 to 0.09 over 20 steps.

**What I learned**
- **The chain rule drives the backward pass.** The forward pass only computes values. The backward pass multiplies each node's local derivative by the gradient arriving from above, moving from the output back to the inputs.
- **Gradients must accumulate with `+=`, not `=`.** If a value is used more than once, each path contributes to its gradient. For `a + a` the correct gradient is 2, but using `=` gives 1 because the second path overwrites the first.
- **Gradients must be zeroed before each backward pass.** Otherwise stale gradients from the previous step are added in.
- **Numerical stability matters.** Computing `tanh` from `exp` overflows for large inputs, so the engine uses `math.tanh`.

## Tech stack

Python and PyTorch. Planned: Hugging Face Transformers and PEFT (for the LoRA phase).

## Limitations

- Scalar-only and slow: every number is a separate `Value` object, with no tensors and no batching.
- Only `tanh` is supported as an activation function, and only plain gradient descent as the optimizer.
- The MLP is trained on a 4-example toy dataset. A low loss there shows that the engine computes correct gradients, not that the model generalises.
