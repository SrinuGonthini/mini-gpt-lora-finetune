# mini-gpt-lora-finetune

Builds a small GPT language model from scratch in PyTorch, then fine-tunes an open pretrained model with LoRA on a custom question-answer dataset. The project is built bottom-up: a hand-written autograd engine, PyTorch training loops, a carefully evaluated tabular classifier, character-level language models, a byte-level BPE tokenizer, causal self-attention, the transformer block and a first Mini-GPT, with LoRA fine-tuning next.

## Status
In progress (phase 3 of 4). The autograd engine, training loops, tabular classifier, bigram and MLP language models, BPE tokenizer, causal self-attention, the transformer block and a first Mini-GPT training run on Tiny Shakespeare are built and tested. The LoRA phase has started: an open model is loaded, baseline answers are recorded and the adapter size is estimated. The PEFT dry run is done and the instruction dataset (300 machine learning examples) is built; the fine-tune and the base-against-adapter evaluation come next.

## Next steps
Compare dropout, learning-rate decay and longer training for the Mini-GPT, train it on a custom text, then fine-tune an open model with LoRA on a 200-500 example question-answer dataset and evaluate it. Evaluate the tokenizer on held-out text and try a larger vocabulary.

## At a glance
| | |
|---|---|
| Goal | A small GPT trained from scratch, then a LoRA fine-tune of an open model on question-answer data |
| Built so far | Autograd engine, MLP, PyTorch loops, loan-default classifier, bigram and MLP character models, BPE tokenizer, causal self-attention head, multi-head attention, transformer block, Mini-GPT |
| Autograd check | 7 automated tests pass; gradients match hand derivation and PyTorch to floating-point precision |
| Key finding (tabular) | A PyTorch MLP did not beat logistic regression on 255,347 loans (test ROC-AUC 0.761 against 0.766); train and validation loss differed by only about 0.002, so dropout and weight decay had nothing to fix |
| Language models (names) | Dev loss falls from 3.30 (uniform guessing) to 2.45 (bigram) to 2.20 (MLP with learned embeddings); test loss 2.19 |
| Attention | One causal head (1,536 parameters) with tests for weights summing to 1, no weight on future positions and unchanged earlier outputs when a later token changes |
| Transformer block | 12,608 parameters for 32 dimensions and 4 heads; tests for output shape, parameter count, causality through the whole block and the residual path |
| Mini-GPT | 209,729 parameters, 5,000 steps (about 5 passes) on Tiny Shakespeare: validation loss 4.40 to 1.75, a perplexity of 5.7 against 12 for a bigram and 65 for guessing; train-validation gap about 0.16 |
| Open model baseline | Qwen2.5-0.5B-Instruct (494,032,768 parameters, 2,355 times my Mini-GPT) answers general machine learning questions fluently but gets a learning-rate question backwards and invents a meaning for LoRA; a rank-8 adapter on `q_proj` and `v_proj` would train 540,672 parameters (0.109%) |
| PEFT dry run | A rank-8 adapter with 540,672 trainable parameters (0.109%, 2.07 MB saved) trained for 100 steps on 12 examples: loss 2.39 to 0.007, base weights unchanged, and the wrong answer about LoRA replaced by the training answer word for word (memorisation, as expected for a dry run) |
| Instruction dataset | 300 short question-and-answer pairs on machine learning in 10 topics: 270 for training, 30 for validation, 20 separate test questions, no leakage found by word overlap; examples average 59 tokens (maximum 74); 204 optimizer steps for 3 epochs at batch size 4 |
| Evaluation habits | Splits before scaling, thresholds and early stopping chosen on validation data, test set used once, a baseline in every comparison |
| Next | LoRA fine-tune, base-against-adapter evaluation |

## Architecture
```mermaid
flowchart TD
    T[Text data] --> BPE[Byte-level BPE tokenizer]
    BPE --> EMB[Token embeddings]
    EMB --> ATT[Causal self-attention head]
    ATT --> BLK[Transformer blocks]
    BLK --> GPT[Mini-GPT trained from scratch]
    GPT --> LORA[LoRA fine-tune of an open model]
    AG[Autograd engine and training loops] -.->|backpropagation, optimisation, evaluation| GPT
    classDef done fill:#d4edda,stroke:#2e7d32
    classDef wip fill:#fff3cd,stroke:#b8860b
    classDef todo fill:#f1f1f1,stroke:#999,stroke-dasharray: 4 3
    class BPE,EMB,ATT,BLK,GPT,AG done
    class LORA wip
```
Green is built, yellow is in progress, dashed grey is planned.

## Tech stack
Python, PyTorch, NumPy, pandas, scikit-learn, matplotlib. Planned: Hugging Face Transformers and PEFT.

## Project plan
- [x] Tensors, autograd and gradient descent basics
- [x] Autograd engine (micrograd) with `Neuron`, `Layer` and `MLP`
- [x] Test suite: gradients against hand derivation and PyTorch
- [x] PyTorch training loop, full-batch against mini-batch
- [x] Tabular classifier with train/validation/test splits and a scikit-learn baseline
- [x] Dropout, weight decay, class weighting, early stopping and a bootstrap comparison
- [x] Bigram language model, counting and neural
- [x] MLP character model with learned embeddings
- [x] Byte-level BPE tokenizer (trained on a 166 KB text, held-out evaluation planned)
- [x] Single causal attention head
- [ ] Seed-to-seed check of the class-weighting result
- [x] Multi-head attention and transformer block
- [x] Mini-GPT trained from scratch (5,000 steps on Tiny Shakespeare; experiments and a custom text are next)
- [x] Open model loaded, tokenizer compared, baseline answers and LoRA size estimate
- [x] PEFT LoRA dry run on 12 question-and-answer pairs
- [x] Instruction dataset (300 machine learning examples) with a validation split and a leakage check
- [ ] LoRA fine-tune, evaluation, blog post and demo

## Datasets
- **Loan default** (tabular classifier): 255,347 loans with 16 features, the target `Default` and 11.6% defaults. It is the cleaned version of the [Loan Default dataset on Kaggle](https://www.kaggle.com/datasets/nikhil1e9/loan-default) used in my Loan Default Prediction API project. Save it as `data/loans_clean.csv`.
- **Names** (bigram and MLP language models): the list of names from [karpathy/makemore](https://github.com/karpathy/makemore). Save it as `data/names.txt`.
- **Tokenizer text**: an English text file saved as `data/text-tokenizer.txt`. The current text has 163,366 characters (169,965 bytes, about 166 KB).
- **Tiny Shakespeare** (Mini-GPT): about 1.1 MB of Shakespeare's plays. Save it as `data/input.txt`.
- **Machine learning Q&A** (LoRA fine-tune): 300 short question-and-answer pairs in 10 topics, saved as `data/qa_raw.jsonl`, plus 20 test questions in `data/test_questions.json`. <!-- TODO: state how the examples were written (by hand, or drafted with an assistant and checked by hand) -->

The `data/` folder is not committed to Git.

## Results

### 1. Autograd engine (micrograd)
`micrograd/value.py` defines a `Value` that stores a number, its gradient and the operation that produced it. It supports `+`, `-`, `*`, `/`, `**`, `exp` and `tanh`, including reflected forms such as `10 - x`. `backward()` orders the graph with a topological sort and applies the chain rule from the output to every input. `micrograd/mlp.py` builds `Neuron`, `Layer` and `MLP` on top.

Gradients for `o = tanh(x1*w1 + x2*w2 + b)` with `x1 = 2, w1 = -3, x2 = 0, w2 = 1, b = 6.8813735870195432`:

| Value | My engine | PyTorch | Hand-derived |
|---|---|---|---|
| o | 0.7071067811865477 | 0.7071067811865476 | 0.70710678 |
| dx1 | -1.5 | -1.4999999999999996 | -1.5 |
| dx2 | 0.5 | 0.4999999999999999 | 0.5 |
| dw1 | 1.0 | 0.9999999999999998 | 1.0 |
| dw2 | 0.0 | 0.0 | 0.0 |
| db | 0.5 | 0.4999999999999999 | 0.5 |

- **The three columns agree to rounding error, and all seven tests pass.** They cover the neuron gradients, `tanh` built from `exp` against the `tanh` method, a numerically stable `tanh`, reflected operations, a node used twice (`a*a + a`), the PyTorch cross-check and a training run.
- **An `MLP(3, [4, 4, 1])` with 41 parameters** trained on 4 examples (learning rate 0.05, seed 42) took the loss from 5.23 to 0.09 in 20 steps.
- **Two bugs the tests caught:** `=` instead of `+=` in a backward function gives the wrong gradient for any node used twice (`a + a` gives 1 instead of 2), and computing `tanh` from `exp` overflows for large inputs.

### 2. The same problem in PyTorch
The 4-example problem was re-trained with the same 3-4-4-1 `tanh` network, the same sum-of-squares loss and learning rate 0.05, once full-batch and once with mini-batches of 2.

![Loss comparison: micrograd against PyTorch](reports/figures/01_loss_comparison.png)

- **All three runs converge to a loss between 0.07 and 0.09** (PyTorch full-batch 0.069, mini-batch 0.081). They start at different points (3.7, 4.8 and 5.2) because PyTorch and micrograd initialise weights differently.
- **The mini-batch run is noisier and rises slightly in the first epoch**, because each update sees only half the data and one step can briefly worsen the other half.
- **Both PyTorch models get every sign right:**

| Target | Full-batch prediction | Mini-batch prediction |
|---|---|---|
| 1.0 | 0.9155 | 0.8621 |
| -1.0 | -0.8985 | -0.9316 |
| -1.0 | -0.8485 | -0.8278 |
| 1.0 | 0.8489 | 0.8520 |

- **A shape bug is worth remembering:** a target of shape `(4,)` against predictions of shape `(4, 1)` broadcast silently into a `(4, 4)` loss and trained the wrong thing.

### 3. Loan-default classifier
The data has 255,347 rows, 16 features plus 2 engineered ones (`LoanToIncome` and `AnnualInterestCost`, both computed from feature columns only). The split is stratified 70/15/15 (178,742 / 38,302 / 38,303 rows). The scaler is fitted on the training rows only. The MLP has two hidden layers (32 and 16 units), outputs raw logits and trains with `BCEWithLogitsLoss` and Adam. The decision threshold is the best F1 on the validation set and is applied to the test set once. A scikit-learn logistic regression uses the same split, features, scaler and threshold rule.

![Train and validation loss](reports/figures/02_tabular_loss.png)

- **The data is imbalanced.** 11.6% of loans default, so always predicting "no default" already scores 88.4% accuracy. Validation accuracy reached only 88.6%, so models are judged on precision, recall, F1, ROC-AUC and PR-AUC.
- **There is no overfitting.** Train loss ended at 0.3105 and validation loss stayed flat at about 0.312 from the second epoch, a gap of about 0.002. The model extracts what these features allow almost immediately. (The y-axis of the chart spans only 0.012, which exaggerates the wiggles.)

Test results of the first 20-epoch run (no early stopping):

| Model | Threshold | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|
| PyTorch MLP | 0.1973 | 0.2996 | 0.5081 | 0.3769 | 0.7611 | 0.3285 |
| Logistic regression | 0.1716 | 0.2972 | 0.5355 | 0.3822 | 0.7660 | 0.3395 |

- **The two models are close, and logistic regression is slightly ahead.** Random guessing gives a PR-AUC of 0.116 and a ROC-AUC of 0.5. At these thresholds about 30% of flagged loans truly default, roughly 2.6 times the base rate.
- **Recall is not compared directly** because the thresholds differ; ROC-AUC and PR-AUC do not depend on the threshold.
- The numbers differ slightly from the Loan Default Prediction API project because this project uses a different split.

### 4. Regularization and early stopping
Four configurations were trained with early stopping (patience 5, best weights restored) and compared on **validation** PR-AUC:

| Config | Best epoch | Stopped at | Val ROC-AUC | Val PR-AUC |
|---|---|---|---|---|
| Baseline | 2 | 7 | 0.7561 | 0.3271 |
| Dropout 0.3 | 6 | 11 | 0.7575 | 0.3238 |
| Weight decay 1e-4 | 2 | 7 | 0.7560 | 0.3278 |
| Class weighting (`pos_weight`) | 0 | 5 | 0.7577 | 0.3311 |

- **Nothing helps much.** All four are within 0.0073 PR-AUC. Dropout and weight decay do not improve on the baseline, which fits the absence of overfitting.
- **`pos_weight` scored highest, by +0.0040, but its best epoch was 0.** Each default counts about 7.6 times in its loss, so its loss values are on a different scale and configurations are compared on PR-AUC and ROC-AUC, not on loss. Whether the lead is larger than seed-to-seed noise has not been tested yet.
- **Test comparison.** A 95% bootstrap interval (1,000 resamples) for the difference between the early-stopped, class-weighted MLP and logistic regression on the test set:

| Metric | 95% interval for MLP minus logistic regression |
|---|---|
| ROC-AUC | [-0.0039, -0.0016] |
| PR-AUC | [-0.0045, -0.0002] |

- **Logistic regression is slightly but consistently better.** Both intervals lie below zero, but the gap is only 0.002 to 0.004 AUC: detectable, yet practically negligible. A simple model matches the neural network, so it is the better choice here. The interval covers test-sampling noise only, not the randomness of training.

### 5. Character-level language models
Both models are trained on the names list with `.` marking the start and end of each name, and scored by average negative log likelihood (NLL, lower is better). Guessing uniformly among the 27 symbols gives ln 27 = 3.2958.

**Bigram model.** Counts of how often each character follows another, with add-one smoothing, give next-character probabilities. The same model is then trained as a neural network (one-hot input, one 27x27 weight matrix, softmax, 200 steps of gradient descent) and ends up at nearly the same loss.

| Model | Average NLL (all bigrams) |
|---|---|
| Uniform guessing, ln 27 | 3.2958 |
| Counting bigram | 2.4546 |
| Neural bigram, 200 steps | 2.4660 |

The two bigram models differ by only 0.011, as expected for the same model fitted two ways. The bigram only sees one previous character, so its samples are poor (for example `momasurailezitynn` and `konimittain`).

**MLP language model.** Each of the previous 3 characters is replaced by a learned 10-number embedding, the three are concatenated (30 numbers), pass through 200 `tanh` units and give 27 logits: 11,897 parameters in total. It trains with mini-batches of 32. The learning rate comes from a sweep (10^-3 to 1) and is divided by 10 for the last 40% of 100,000 steps. The shuffled names are split 80/10/10; the dev split guides choices and the test split is used once. The bigram baseline is counted on the **train** names only and scored on dev, so the comparison is fair.

![Learning-rate search](reports/figures/03_lr_search.png)
![MLP train and dev loss](reports/figures/04_mlp_loss.png)
![Character embeddings](reports/figures/05_embeddings.png)

| Model | Loss |
|---|---|
| Uniform guessing, ln 27 | 3.2958 (dev) |
| Bigram, counts from train names | 2.4533 (dev) |
| MLP, 3-character context | 2.1721 (train), 2.1959 (dev), 2.1949 (test) |

- **The MLP beats the bigram by 0.26 on dev (10.5% lower).** Train, dev and test losses are within 0.025 of each other, so it is not overfitting. Samples such as `carmah`, `amille` and `mili` look like names.
- **The learning-rate sweep bottoms out near log10(lr) = -0.82 (about 0.15).** I used 0.1.
- **Decaying the learning rate gave the largest single gain.** At step 60,000 the train loss was 2.38; ten thousand steps after dividing the rate by 10 it was 2.18.
- **A badly scaled start wastes early steps.** The first mini-batch loss was 27.88 against the 3.30 expected from a model that starts out guessing uniformly, because the last layer is initialised with large random weights. The loss falls from 23.5 to about 4 in the first few thousand steps. Scaling the last layer's weights down and setting its bias to zero would start near 3.30.
- **Embeddings (first two of 10 dimensions):** most consonants form one tight cluster; the vowels `a`, `e`, `o` and `u` sit apart from it, and `i`, `y`, `q` and `s` are outliers. Two dimensions show only part of the structure.

### 6. Byte-level BPE tokenizer
`makemore/bpe.py` starts from the 256 UTF-8 byte values and repeatedly merges the most frequent adjacent pair into a new token, for 256 merges (vocabulary 512). Encoding replays the merges and always applies the **earliest-learned** one that is present. Decoding joins the tokens' bytes. Because everything is bytes, any string round-trips, including `café 你好`: the round-trip checks on six sample strings and on the first 5,000 characters of the training text all pass.

The training text has 163,366 characters but 169,965 bytes, because some characters take 2 to 3 bytes in UTF-8. The same 512-token tokenizer was trained on four texts of increasing size, and compression (bytes per token, higher is better) was measured on the training text itself and on four unseen sentences:

| Training text | On the training text | `hello world` | Fox sentence | `naive cafe resume` | Digits |
|---|---|---|---|---|---|
| 2,101 bytes | 3.05 | 1.38 | 1.33 | 1.31 | 1.00 |
| 9,462 bytes | 2.41 | 1.83 | 1.69 | 1.42 | 1.00 |
| 59,566 bytes | 2.22 | 1.83 | 1.63 | 1.55 | 1.00 |
| 169,965 bytes | 2.22 | 1.57 | 1.69 | 1.42 | 1.00 |

Final run, compared with GPT-2's tokenizer (tiktoken):

| Text | Bytes | My tokens (512 vocab) | Bytes per token | GPT-2 tokens |
|---|---|---|---|---|
| Training text | 169,965 | 76,608 | 2.22 | not measured |
| `hello world` | 11 | 7 | 1.57 | 2 |
| `The quick brown fox jumps over the lazy dog.` | 44 | 26 | 1.69 | 10 |
| `naive cafe resume` | 17 | 12 | 1.42 | 4 |
| `12345 + 67890 = 80235` | 21 | 21 | 1.00 | 9 |

- **Memorising shrinks, then levels off.** Compression of the training text falls from 3.05 to 2.22 as the text grows from 2 KB to 58 KB, and stays at 2.22 at 166 KB. Over the three text sentences, the gap between training-text and unseen-text compression falls from about 1.7 to about 0.6 and then stays there.
- **With 256 merges, the vocabulary is now the limit, not the amount of text.** Unseen-sentence compression no longer improves consistently (`hello world` 1.83 to 1.57, the fox sentence 1.63 to 1.69, `naive cafe resume` 1.55 to 1.42). Four short sentences are also a noisy test, so a held-out slice of the text is the better measure.
- **Digits are not merged at all** (21 tokens for 21 bytes), because the text contains almost no numbers.
- **GPT-2 produces far fewer tokens** because its vocabulary is about 50,000 against 512 and it was trained on a vastly larger corpus.
- **It also splits text with a regex before merging**, so merges never cross word and punctuation boundaries, and it has special tokens such as `<|endoftext|>`. Mine merges across spaces and punctuation.
- **Next:** hold out 10% of the text and measure compression on it, try a larger vocabulary (for example 1,024), and stop merging when the best pair occurs fewer than twice.

### 7. Causal self-attention
`makemore/attention_head.py` builds one attention head in steps, with 32-dimensional embeddings, sequences of 8 tokens and a head size of 16.

- **Three ways of averaging the past agree.** Loops, one matrix multiply with a normalised lower-triangular matrix, and a softmax over a masked matrix of zeros give identical results (checked with `torch.allclose`). The third form is the one attention generalises.
- **One head of self-attention.** Each position produces a query, a key and a value. The scores `q @ k.T` are scaled by `head_size ** -0.5`, the future is masked with `-inf`, and a softmax turns each row into weights that average the values.
- **A `Head` module** stores the mask as a buffer (saved with the model, not trained) and slices it to the sequence length, so sequences shorter than the block size also work.

| Check | What it shows |
|---|---|
| Attention weights have shape (4, 8, 8) and every row sums to 1 | Each output is a proper weighted average |
| Weights above the diagonal are exactly 0 | No position looks at a later one |
| The first position has weight 1.0 on itself | It has nothing earlier to attend to |
| Output shape (4, 8, 16) with 1,536 parameters (3 matrices of 32 x 16, no biases) | The head has the intended size |
| Changing the last token leaves every earlier output unchanged, and changes the last output | Causality holds through the whole module |
| A sequence of 5 tokens, shorter than the block size of 8, works | The mask is sliced correctly |

### 8. Transformer block
`makemore/transformer.py` assembles the block from the attention head: **multi-head attention** (4 heads of size 8, concatenated and mixed by a linear projection), a **feed-forward network** (32 to 128 to 32 with a ReLU) and two **layer norms**, joined with residual connections in the pre-norm form `x = x + attention(norm(x))` then `x = x + feedforward(norm(x))`. The block keeps the shape (batch, time, 32), so blocks can be stacked.

| Part | Parameters (32 dimensions, 4 heads) |
|---|---|
| Four attention heads (3 matrices of 32 x 8 each, no biases) | 3,072 |
| Output projection (32 x 32 plus bias) | 1,056 |
| Feed-forward network (32 x 128 and 128 x 32, with biases) | 8,352 |
| Two layer norms (weight and bias each) | 128 |
| **One block** | **12,608** |
| Three blocks plus a final layer norm | 37,888 |

| Check | What it shows |
|---|---|
| Output shape equals input shape | Blocks can be stacked |
| 12,608 parameters | The architecture matches the specification |
| Changing the last token leaves every earlier output unchanged, and changes the last output | Causality holds through attention, feed-forward and layer norm |
| With both sub-layers' last linear layers set to zero, the block returns its input | The residual path works |
| A head of size 64 in a program whose other head size is 8 matches a reference attention | Each head scales by its own size |

- **The feed-forward network holds most of the parameters** (8,352 of 12,608), more than the attention heads (3,072).
- **Layer norm and the feed-forward network work on each position separately**, so only attention mixes positions, and its mask keeps the whole block causal.

### 9. Mini-GPT
`src/mini_gpt.py` assembles the model from the blocks above, with every size taken from a `Config` object: token and position embeddings (64 dimensions, a context of 32 characters), 4 transformer blocks with 4 heads each, a final layer norm and a linear layer to the vocabulary of 65 characters. It has 209,729 parameters. Training uses AdamW (constant learning rate 1e-3), batches of 32 sequences of 32 characters and 5,000 steps, which is about 5.1 passes over the 1.0 million training characters (the first 90% of Tiny Shakespeare). The loss is averaged over 200 batches of each split every 500 steps and at the last step.

| Step | Train loss | Validation loss | Gap (validation minus train) |
|---|---|---|---|
| 0 | 4.4112 | 4.4023 | -0.009 |
| 500 | 2.1562 | 2.1891 | 0.033 |
| 1,000 | 1.9434 | 2.0173 | 0.074 |
| 1,500 | 1.8278 | 1.9346 | 0.107 |
| 2,000 | 1.7517 | 1.8991 | 0.147 |
| 2,500 | 1.7055 | 1.8574 | 0.152 |
| 3,000 | 1.6742 | 1.8383 | 0.164 |
| 3,500 | 1.6446 | 1.8060 | 0.161 |
| 4,000 | 1.6180 | 1.7812 | 0.163 |
| 4,500 | 1.6017 | 1.7505 | 0.149 |
| 4,999 | 1.5850 | 1.7483 | 0.163 |

**Baselines.** A bigram model counted on the training text only (add-one smoothing) and scored on the same validation text gets 2.4819.

| Model | Validation loss | Perplexity |
|---|---|---|
| Uniform guessing among 65 characters | 4.1744 | 65 |
| Bigram (counts from the training text) | 2.4819 | 12.0 |
| Mini-GPT, 5,000 steps | 1.7483 | 5.7 |

- **The Mini-GPT beats the bigram by 0.73 (29.6% lower).** A perplexity of 5.7 means the model is about as unsure as a choice among six equally likely characters, against 12 for the bigram and 65 for guessing.
- **It starts close to uniform guessing.** The first loss is 4.41 against ln 65 = 4.17. The first version, which lacked a final layer norm, started at 4.66.
- **Learning is slowing down.** Validation loss fell by 0.031 between steps 4,000 and 4,500 but by only 0.002 over the last 500 steps. The learning rate was constant; the character-name MLP gained most from decaying it.
- **The train-validation gap rose to about 0.16 by step 3,000 and then stayed there.** Validation loss kept falling, so this is not overfitting in the sense of a rising validation loss, but the model fits the training text better than unseen text. Dropout is the next thing to test.
- **Fixing the first version's bugs helped a little.** That version (2,000 steps, no final layer norm) had validation loss 2.0640 at step 1,000 and 1.9623 at step 1,500, against 2.0173 and 1.9346 now. The comparison is approximate, because the new runs average 200 batches per evaluation instead of 50. Two runs of the new code agree to within 0.009 at every step, which gives a sense of the run-to-run noise.
- **Bugs fixed since the first run:** the final layer norm is applied, attention scores are scaled by the head size (16) instead of the embedding size (64), generation crops the context to `block_size` (it used `batch_size` and worked only because both were 32), and `estimate_loss` switches back to training mode after both splits are evaluated.

**Sampling temperature.** The same model generates 500 characters at five temperatures (the logits are divided by the temperature before the softmax):

| Temperature | What the text looks like | Excerpt |
|---|---|---|
| 0.3 | Real words, but it loops on the same phrases | `the courtain to the will to the partion to the courtain` |
| 0.5 | Readable layout, mostly real words, some invented ones | `HENRY BOLINGBROKE: For our will armiss, no poor execution the norts.` |
| 0.8 | More invented words, still a play's layout | `BRAPTA: No, this is as it To the crown, theat have and wicking hers` |
| 1.0 | Frequent invented words and broken sentences | `Or 'tis not sun to both; for whice, How unsaliciver we worrorn.` |
| 1.5 | Mostly gibberish, only the layout survives | `Barrumentor unymredio Thou gend which vhusants` |

- **Low temperature trades variety for repetition, high temperature trades sense for invention.** The most readable text is around 0.5 to 0.8.
- **The layout is learned at every temperature.** Speaker names in capitals followed by a colon, line breaks and punctuation appear even at 1.5. Real character names (`HENRY BOLINGBROKE`, `HASTINGS`) are reproduced because they occur many times in the training text; spelling and grammar are not learned at this size.

### 10. Open model baseline before LoRA
`src/open_model.py` loads `Qwen/Qwen2.5-0.5B-Instruct` (Apache-2.0 licence) in float32 on a CPU, inspects it, and records its answers to five prompts so the same prompts can be re-run after the LoRA fine-tune. The greedy answers are saved to `reports/baseline_answers.json`.

| Property | Value |
|---|---|
| Parameters | 494,032,768 (2,355 times my Mini-GPT's 209,729) |
| Layers and hidden size | 24 layers, 896 dimensions |
| Attention heads | 14 query heads and 2 key/value heads (grouped-query attention, head size 64) |
| Vocabulary | 151,643 tokens in the tokenizer, 151,936 rows in the embedding table |
| Speed on a CPU | 6.0 to 8.5 tokens per second (mean 6.6) |

The parameter count adds up exactly: 24 layers of 14,912,384 parameters plus the final norm make 357,898,112, and the embedding table is 151,936 x 896 = 136,134,656, which is 27.6% of the model. The total of 494,032,768 counts the embedding table once, so the output layer shares it.

**Tokenizer.** The number of tokens for four texts, with my 512-token BPE from section 6 and GPT-2 for comparison:

| Text | My BPE (512) | GPT-2 | Qwen2.5 |
|---|---|---|---|
| `hello world` | 7 | 2 | 2 |
| `The quick brown fox jumps over the lazy dog.` | 26 | 10 | 10 |
| `naive cafe resume` | 12 | 4 | 4 |
| `12345 + 67890 = 80235` | 21 | 9 | 19 |

- **Qwen matches GPT-2 on ordinary text and uses about three times fewer tokens than my 512-token BPE**, because its vocabulary is about 300 times larger.
- **Qwen splits numbers into single digits** (19 tokens against GPT-2's 9), a deliberate choice that makes arithmetic easier to learn.
- **The chat template adds special tokens** (`<|im_start|>`, `<|im_end|>`) and a default system prompt ("You are Qwen, created by Alibaba Cloud...") when none is given; prompts must be built with `apply_chat_template`.

**Baseline answers** (greedy decoding, limited to 150 new tokens, so some answers stop mid-sentence):
- **General questions are fluent and mostly right** (neural networks, overfitting).
- **Subtler questions contain errors.** The learning-rate answer says a smaller rate leads to faster convergence and overshooting, which is backwards. The answer on imbalanced data lists overfitting and gives a 50% / 50% split as its example of imbalance.
- **It invents a meaning for LoRA.** Asked to summarise LoRA, it describes "Low-Rate Amplification" for wireless networks, confusing it with the LoRa radio technology. This is the kind of gap a domain question-answer fine-tune should close.

**LoRA size estimate.** With rank 8 on the query and value projections:

| Matrix | Shape | Per-layer adapter (8 x (in + out)) | Share of that matrix |
|---|---|---|---|
| `q_proj` | 896 x 896 | 14,336 | 1.8% |
| `v_proj` | 128 x 896 | 8,192 | 7.1% |

Over 24 layers that is 540,672 trainable parameters: 0.109% of the model, or 0.151% of the 357.9 million non-embedding parameters, and about 2.1 MB when saved in float32. The `v_proj` matrix is small because of grouped-query attention (2 key/value heads of size 64).

### 11. PEFT dry run
`src/peft_dry_run.py` wraps the open model with a LoRA adapter (rank 8, alpha 16, dropout 0.05, on `q_proj` and `v_proj`) and trains only the adapter for 100 steps (batches of 4, AdamW, learning rate 2e-4) on 12 short question-and-answer pairs about LoRA, PEFT and fine-tuning. Each example is the chat template of the question plus the answer and the end token. The prompt tokens have label -100, so only the answer contributes to the loss, and batches are padded with label -100 and attention mask 0.

| Check | Result |
|---|---|
| Trainable parameters before PEFT | 494,032,768 of 494,032,768 |
| Trainable parameters after PEFT | 540,672 of 494,573,440 (0.1093%), exactly the estimate in section 10 |
| Every trainable parameter belongs to an adapter (`lora_` in its name) | Passes |
| Matrix `B` starts at zero | Passes |
| After training: base weight identical, `B` no longer zero, loss lower than at the start | Passes |
| Saved adapter size | 2.07 MB (540,672 float32 parameters, about 2.1 MB expected) |

Loss on the 4 examples of each step (a noisy single-batch value):

| Step | 5 | 10 | 20 | 30 | 50 | 70 | 100 |
|---|---|---|---|---|---|---|---|
| Loss | 2.386 | 2.014 | 1.723 | 1.325 | 0.495 | 0.061 | 0.0065 |

The same question, "What does LoRA stand for?" (one of the 12 training questions), with greedy decoding:

| Model | Answer |
|---|---|
| Adapter disabled (base model) | `LoRA stands for "Low-Rank Communication"`... in fact: `LoRA stands for "Low-Rate Communication". It refers to the technology that allows low-cost and high-speed data transmission over long distances using cellular networks.` (and more about wireless networks) |
| Adapter enabled, after 30 steps (loss about 1.3) | `LoRA stands for Learned Random Access. It is an approach that allows fine-tuning of large models with small amounts of data.` |
| Adapter enabled, after 100 steps (loss 0.0065) | `LoRA stands for Low-Rank Adaptation. It is a technique used to fine-tune large language models by training a small number of additional parameters.` |

- **The pipeline works end to end.** Masking, padding, gradients on the adapter only, a frozen base model and saving all behave as intended, and the adapter is about 1/470 of the size of the 1 GB model.
- **The model learned the answer, by memorising it.** After 100 steps of 4 examples (400 presentations, about 33 passes over 12 examples) the loss is close to zero and the answer to the training question is the training answer word for word. After 30 steps it had only changed the style (short sentences about fine-tuning) and still got the fact wrong.
- **This says nothing about generalisation.** The 12 examples were seen over 30 times and no validation set was used. The real fine-tune uses 200-500 varied examples, about 3 epochs, a validation set and test questions the model has never seen.
- **The base model is consistently wrong about LoRA.** Section 10 gave "Low-Rate Amplification" and this run gives "Low-Rate Communication"; both come from confusing LoRA with the LoRa radio technology.

### 12. Instruction dataset
`src/build_dataset.py` validates, de-duplicates, checks and splits the data for the LoRA fine-tune. The examples are 300 short question-and-answer pairs about machine learning, in 10 topics of 30 examples each: data preparation, language model training, LoRA and PEFT, machine learning, model evaluation, neural networks, PyTorch, Python fundamentals, tokenization and transformers. Each becomes a chat example, `{"messages": [{"role": "user", ...}, {"role": "assistant", ...}]}`.

| Statistic | Value |
|---|---|
| Raw examples | 300 |
| Exact duplicate questions removed | 0 |
| Training questions with word overlap of 0.8 or more with a test question | 0 (the 20 test questions are kept apart) |
| Examples per topic | 30 |
| Split (10% of each topic held out) | 270 training, 30 validation |
| Average length | 6.85 words per question, 16.37 words per answer (shortest 11, longest 26) |
| Chat-template length | mean 58.8 tokens, maximum 74, none above 256 |
| Optimizer steps at batch size 4 | 68 per epoch (67.5 rounded up), 204 for 3 epochs; 34 per epoch and 102 for 3 epochs at batch size 8 |

- **The answers are one-sentence definitions.** The base model writes paragraphs of 100 or more tokens, so a fine-tuned model should visibly shorten its answers, as well as learn the definitions.
- **The first token-length check counted characters, not tokens.** `apply_chat_template(tokenize=False)` returns a string, so `len()` gave a mean of 622 and reported every example as longer than 256. Counting tokens with the tokenizer gives a mean of 59 and a maximum of 74.
- **Validation questions come from the same topics as training**, so the validation loss measures new examples of known topics, not unseen topics. A check for near-copies between validation and training questions is still to be reported.

## Project structure
```
micrograd/       value.py (autograd engine), mlp.py (Neuron, Layer, MLP), tests.py (7 tests)
makemore/        bigram.py, mlp_chars.py, bpe.py, attention_head.py, transformer.py
src/             data.py (loan-data splits), pytorch_loop.py, classifier.py, dropout_es.py, mini_gpt.py,
                 open_model.py, peft_dry_run.py, build_dataset.py
reports/         figures/ (charts) and CSV result tables
data/            datasets (not committed)
README.md
```

## How to run
Requires Python 3.11+.

1. Install dependencies:
   ```
   pip install torch scikit-learn pandas numpy matplotlib tiktoken transformers peft
   ```
2. Put the datasets in `data/` as described above.
3. Run the pieces:
   ```
   python micrograd/tests.py                 # all seven tests print "passed"
   python src/pytorch_loop.py                # toy problem, writes the loss comparison figure
   python src/classifier.py                  # loan-default MLP against logistic regression
   python src/dropout_es.py                  # trains four small models and runs the bootstrap
   python makemore/bigram.py                 # counting and neural bigram
   python makemore/mlp_chars.py              # a few minutes on CPU
   python makemore/bpe.py                    # trains the tokenizer and compares it with tiktoken
   python makemore/attention_head.py         # attention head; silent when every assert passes
   python makemore/transformer.py            # transformer block and stack; silent when every assert passes
   python src/mini_gpt.py                    # trains the mini-GPT on data/input.txt and prints a sample
   python src/open_model.py                  # loads Qwen2.5-0.5B-Instruct, saves baseline answers (needs transformers)
   python src/peft_dry_run.py                # LoRA adapter on 12 examples, 100 steps (needs peft)
   python src/build_dataset.py               # validates and splits data/qa_raw.jsonl into train and validation files
   ```

## What I learned
- **The chain rule drives the backward pass.** The forward pass only computes values. Gradients accumulate with `+=`, and must be zeroed before each backward pass.
- **Check shapes and print results.** Silent errors (a broadcast loss, a slice left in the code, a shuffled list that was never used) were the most common mistakes. Notebook-style bare expressions print nothing in a script.
- **Prevent leakage.** Fit scalers on the training set only, and choose thresholds, epochs and configurations on validation data. The test set is used once.
- **Always compare with a baseline.** A trivial predictor, logistic regression, uniform guessing (ln 27) and a bigram model each put a number in perspective, and the baseline must be fitted fairly (counts from the training split only).
- **Measure on held-out data.** The tokenizer looked good on its own training text and weaker on new text, and the gap shrank as the training text grew from 2 KB to 58 KB, then stayed about the same at 166 KB.
- **Report null results.** The neural network did not beat logistic regression, and dropout did not help when there was no overfitting.
- **Initialisation and learning-rate schedules matter.** A start 8 times above the expected loss and a late learning-rate decay changed the MLP's training far more than any architecture choice.
- **A method must use its own parameters, not globals.** The attention head scaled its scores by a module-level `head_size`, which only worked because both were 16. A test with a head of a different size catches it.
- **A test must be able to fail.** A causality test once passed vacuously because it changed `x` instead of its copy `x2`, so it compared the model with itself. A test should be shown to fail on deliberately broken code, for example with the mask removed.
- **Attention is a weighted average with a mask.** Making the weights depend on the data (queries and keys) and blocking the future is all that separates it from simple averaging.
- **Equal settings hide bugs.** `generate` cropped the context to `batch_size` instead of `block_size`, and it worked only because both were 32. A parameter count cannot see a layer that is defined but never called (the final layer norm), so tests should check behaviour: change a layer's weights and see whether the output changes.
- **Read a loss in context.** A validation loss of 1.75 on 65 characters is a perplexity of about 5.7, against 12 for a bigram and 65 for guessing; a number means little without a baseline.
- **Steps are the number of batches times the epochs.** 270 examples at batch size 4 are 68 steps per epoch (rounded up), so 3 epochs are 204 steps; examples times epochs is not the step count.
- **Check the unit of a length.** `len()` of a chat-template string counts characters; tokens need the tokenizer. A statistic that says 100% of examples are too long deserves a second look.
- **A dry run proves the mechanics, not the learning.** After 30 steps on 12 examples the adapter changed how the model answered but not what it said; after 100 steps the loss was 0.007 and the model repeated a training answer word for word. That shows the pipeline works and the model can memorise, which says nothing about generalisation.
- **Compare with and without the adapter in one session.** `disable_adapter()` gives a clean before-and-after on the same prompt, with no second model to load.
- **Check what a test actually runs.** A determinism check used `prompt[0]`, which is the first character of a string, not the first prompt, so it tested the one-letter prompt "S".
- **A fluent model can be confidently wrong.** The open model explains overfitting well but reverses the effect of a small learning rate and invents a meaning for LoRA.
- **A LoRA adapter is tiny.** Rank 8 on two matrices per layer is 0.109% of the model, and the adapter parameters per matrix are r x (in + out), not in x out.
- **Temperature trades repetition for invention.** Below 0.5 the Mini-GPT loops on the same phrases; above 1.0 it invents words and then gibberish. The readable range is narrow.
- **Count passes over the data, not steps.** Batch size x block size x steps divided by the training characters: 5,000 steps of 32 x 32 characters is about 5 passes over a 1 MB text, not 2.
- **Small fixes show up in the numbers.** Applying the final layer norm brought the first loss from 4.66 to 4.41 against an ideal 4.17, and validation loss was lower at every step the two runs share.

## Limitations
- micrograd is scalar-only and slow, supports only `tanh`, `exp` and `**` as non-linearities, and uses plain gradient descent.
- The 4-example toy problem shows that gradients are correct, not that a model generalises.
- The tabular results come from a single split, and the main sweep from a single seed. The ROC-AUC of about 0.76 is moderate, and the dataset appears synthetic, so the results show the pipeline and not real lending behaviour.
- The threshold maximises F1 and ignores the real costs of a missed default against a false alarm.
- The language models learn names only, with a 3-character context, so their losses do not transfer to other text. The MLP's initialisation was not tuned.
- The tokenizer was trained on 166 KB of text, has a vocabulary of only 512, is written in plain Python (slow on large inputs) and has no regex pre-splitting, so it is not compatible with tiktoken's vocabulary.
- The instruction data is 300 short, definition-style answers on machine learning, so a fine-tuned model will mostly learn a concise answer style and a few definitions; the validation loss does not measure unseen topics.
- The dry run used 12 examples and 100 steps and memorised them; it did not test reworded questions or unrelated questions, and the step time was not recorded.
- The open-model baseline uses five prompts, greedy decoding and a 150-token limit, and no automatic scoring. The size estimate counts only the query and value projections.
- The Mini-GPT is tiny (about 210,000 parameters, a 32-character context) and was trained for 5,000 steps (about 5 passes) on one text with a constant learning rate, so its samples still contain many invented words. No dropout or longer-training comparison is reported yet, and the model is not covered by automated tests.
