import json
import math
import time
import random
import re
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig, get_peft_model
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
MAX_LEN = 256
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float32)
device = "cuda" if torch.cuda.is_available() else "cpu"


def load_jsonl(path):
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


train = load_jsonl(ROOT / "data" / "train.jsonl")
val = load_jsonl(ROOT / "data" / "val.jsonl")
tests = json.loads((ROOT / "data" / "test_questions.json").read_text(encoding="utf-8"))

q = lambda ex: ex["messages"][0]["content"]
a = lambda ex: ex["messages"][1]["content"]


def token_len(example):
    text = tokenizer.apply_chat_template(
        example["messages"], tokenize=False, add_generation_prompt=False
    )
    token_ids = tokenizer(text, add_special_tokens=False)["input_ids"]

    return len(token_ids)


lengths = [token_len(ex) for ex in train]
assert 0 < max(lengths) <= 512

words = lambda t: set(re.sub(r"[^a-z0-9 ]", "", t.lower()).split())
jaccard = lambda x, y: len(words(x) & words(y)) / max(1, len(words(x) | words(y)))

answer_count = {}

for ex in train:
    answer = a(ex)
    answer_count[answer] = answer_count.get(answer, 0) + 1

sorted_answers = sorted(answer_count.items(), key=lambda item: item[1], reverse=True)

print(f"Distinct answers: {len(answer_count)}")

for answer, count in sorted_answers[:5]:
    print(f"Count: {count}")
    print(f"Answer: {answer}")

similar_pairs = []

for val_ex in val:
    val_question = q(val_ex)

    best_score = 0
    best_train_question = None

    for train_ex in train:
        train_question = q(train_ex)

        score = jaccard(val_question, train_question)
        if score > best_score:
            best_score = score
            best_train_question = train_question
    similar_pairs.append((best_score, val_question, best_train_question))

high_count = 0
for pair in similar_pairs:
    if pair[0] >= 0.6:
        high_count += 1

share = high_count / len(similar_pairs)

top_five = sorted(similar_pairs, key=lambda pair: pair[0], reverse=True)[:5]

for pair in top_five:
    print(f"Similarity: {pair[0]:.2f}")
    print(f"validation: {pair[1]}")
    print(f"training: {pair[2]}")

short_answers = []

for ex in train:
    ans = a(ex)
    short_answers.append(ans)
    if "{{" in ans or "[" in ans:
        print(ans)

unique_ans = set(short_answers)

top_short_answers = sorted(unique_ans, key=lambda answer: len(answer.split()))[:10]

for answer in top_short_answers:
    print(f"words: {len(answer.split())}")
    print(f"Answer: {answer}")

count = 0

for ex in train:
    ans = a(ex)
    if "http" in ans or "$" in ans or re.search(r"\b\d{10}\b", ans):
        count += 1
        print(ans)

print(f"Answers with invented specifics: {count}")


@dataclass
class TrainConfig:
    r: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    lr: float = 2e-4
    batch_size: int = 4
    epochs: int = 3
    max_len: int = 256
    every_eval: int = 20
    seed: int = 1337


def plan(cfg, n_examples, seconds_per_step):
    step_per_epoch = math.ceil(n_examples / cfg.batch_size)
    total_steps = step_per_epoch * cfg.epochs
    examples_seen = n_examples * cfg.epochs
    estimated_mins = total_steps * seconds_per_step / 60
    return {
        "step_per_epoch": step_per_epoch,
        "total_steps": total_steps,
        "examples_seen": examples_seen,
        "estimated_mins": estimated_mins,
    }


cfg = TrainConfig()
print(plan(cfg, len(train), seconds_per_step=10.0))

if device == "cuda":
    print(
        torch.cuda.get_device_name(0),
        f"{torch.cuda.get_device_properties(0).total_memory / 2**30:.1f} GB",
    )

config = LoraConfig(
    r=8,
    lora_alpha=16,
    lora_dropout=0.05,
    target_modules=["q_proj", "v_proj"],
    task_type="CAUSAL_LM",
)

model = get_peft_model(model, config)
model.to(device)
print(model.print_trainable_parameters())


def build_example(question, answer_text):
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": question}],
        tokenize=False,
        add_generation_prompt=True,
    )
    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    answer_ids = tokenizer(answer_text + "<|im_end|>", add_special_tokens=False)[
        "input_ids"
    ]
    input_ids = prompt_ids + answer_ids
    labels = [-100] * len(prompt_ids) + answer_ids

    input_ids = input_ids[:MAX_LEN]
    labels = labels[:MAX_LEN]

    return input_ids, labels


def collate(batch):
    max_len = max(len(input_ids) for input_ids, labels in batch)

    pad_inputs = []
    pad_labels = []
    attention_mask = []
    for input_ids, labels in batch:
        pad_len = max_len - len(input_ids)
        pad_inputs.append(input_ids + [tokenizer.pad_token_id] * pad_len)
        pad_labels.append(labels + [-100] * pad_len)
        attention_mask.append([1] * len(input_ids) + [0] * pad_len)

    return {
        "input_ids": torch.tensor(pad_inputs, dtype=torch.long),
        "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
        "labels": torch.tensor(pad_labels, dtype=torch.long),
    }


start = time.perf_counter()
params = (p for p in model.parameters() if p.requires_grad)
optimizer = torch.optim.AdamW(params, lr=cfg.lr)
losses = []
for step in range(5):
    batch_example = random.sample(train, cfg.batch_size)
    batch_data = [build_example(q(ex), a(ex)) for ex in batch_example]
    batch = collate(batch_data)
    batch = {k: v.to(device) for k, v in batch.items()}
    optimizer.zero_grad()
    loss = model(**batch).loss
    loss.backward()
    optimizer.step()
    losses.append(loss.item())
    print(f"step: {step + 1} loss: {loss.item():.4f}")
if device == "cuda":
    torch.cuda.synchronize()
end = time.perf_counter()

seconds_per_step = (end - start) / 5
print(f"Seconds_per_step: {seconds_per_step:.2f}")
print(plan(cfg, len(train), seconds_per_step))
