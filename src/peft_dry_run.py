import random
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
torch.manual_seed(1337)
random.seed(1337)

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float32)

total = sum(p.numel() for p in model.parameters())
total_before = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"before PEFT {total_before:,} of {total:,} parameters are trainable")
assert total_before == total

config = LoraConfig(
    r=8,
    lora_alpha=16,
    lora_dropout=0.05,
    target_modules=["q_proj", "v_proj"],
    task_type="CAUSAL_LM",
)
model = get_peft_model(model, config)
model.print_trainable_parameters()

trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
assert trainable == 540672
assert all("lora_" in n for n, p in model.named_parameters() if p.requires_grad)

q0 = model.base_model.model.model.layers[0].self_attn.q_proj
base_before = q0.base_layer.weight.detach().clone()
B_before = q0.lora_B["default"].weight.detach().clone()
assert torch.count_nonzero(B_before) == 0

pairs = [
    (
        "What does LoRA stand for?",
        "LoRA stands for Low-Rank Adaptation. It is a technique used to fine-tune large language models by training a small number of additional parameters.",
    ),
    (
        "What is PEFT?",
        "PEFT stands for Parameter-Efficient Fine-Tuning. It allows us to adapt pretrained models to new tasks without updating all their parameters.",
    ),
    (
        "What is fine-tuning?",
        "Fine-tuning is the process of taking a pretrained model and training it further on a specific dataset to improve its performance on a particular task.",
    ),
    (
        "How does LoRA work?",
        "LoRA keeps the original model weights frozen and introduces small trainable low-rank matrices that modify the behavior of selected layers.",
    ),
    (
        "Why do we use LoRA?",
        "LoRA reduces the number of trainable parameters, making fine-tuning more memory-efficient and often less computationally expensive.",
    ),
    (
        "What is the difference between LoRA and full fine-tuning?",
        "Full fine-tuning updates the original model parameters, while LoRA freezes the original weights and trains small additional matrices.",
    ),
    (
        "What are frozen parameters?",
        "Frozen parameters are model weights that are not updated during training. Their values remain unchanged while other trainable parameters are optimized.",
    ),
    (
        "What is the rank in LoRA?",
        "Rank determines the size of the low-rank matrices used by LoRA. A smaller rank uses fewer trainable parameters, while a larger rank provides more adaptation capacity.",
    ),
    (
        "What is a LoRA adapter?",
        "A LoRA adapter is a collection of small trainable weights added to selected layers of a pretrained model to adapt it to a new task.",
    ),
    (
        "What is the learning rate in fine-tuning?",
        "The learning rate controls how much trainable parameters change during each optimization step. A very high learning rate can make training unstable.",
    ),
    (
        "What is the difference between training and fine-tuning?",
        "Training from scratch starts with randomly initialized model parameters, while fine-tuning starts with a pretrained model and adapts it using additional training data.",
    ),
    (
        "What is overfitting during fine-tuning?",
        "Overfitting happens when a model learns the training examples too closely and performs poorly on new, unseen examples.",
    ),
]
assert len(pairs) >= 12

print(f"Total Q&A pairs: {len(pairs)}")


def build_example(question, answer_text, max_len=256):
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

    input_ids = input_ids[:max_len]
    labels = labels[:max_len]

    return input_ids, labels


ids, labels = build_example(
    "What does LoRA stand for?",
    "LoRA stands for Low-Rank Adaptation. It is a technique used to fine-tune large language models by training a small number of additional parameters.",
)

assert len(ids) == len(labels) and labels[0] == -100 and labels[-1] != -100
assert sum(1 for t in labels if t != -100) < len(labels)

data = [build_example(q, a) for q, a in pairs]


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


params = [p for p in model.parameters() if p.requires_grad]
optimizer = torch.optim.AdamW(params, lr=2e-4)
model.train()
losses = []
for step in range(30):
    batch_examples = random.sample(data, 4)
    batch = collate(batch_examples)
    outputs = model(**batch)
    loss = outputs.loss
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    losses.append(loss.item())
    if (step + 1) % 5 == 0:
        print(f"step{step + 1}: Loss {loss.item():.4f}")


q0 = model.base_model.model.model.layers[0].self_attn.q_proj
assert torch.equal(q0.base_layer.weight, base_before)
assert torch.count_nonzero(q0.lora_B["default"].weight) > 0
assert sum(losses[-5:]) / 5 < sum(losses[:5]) / 5
assert labels[-1] == tokenizer.convert_tokens_to_ids("<|im_end|>")


def answer(question):

    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": question}],
        tokenize=False,
        add_generation_prompt=True,
    )

    inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=100,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )

    generated_ids = output[0][inputs["input_ids"].shape[1] :]

    return tokenizer.decode(generated_ids, skip_special_tokens=True)


model.eval()
question = pairs[0][0]
with model.disable_adapter():
    base_answer = answer(question)
lora_answer = answer(question)

print(f"Base Answer: {base_answer}")
print(f"LoRA Answer: {lora_answer}")

out_dir = ROOT / "reports" / "lora_dry_run"

model.save_pretrained(out_dir)

adapter_file = out_dir / "adapter_model.safetensors"

size_mb = adapter_file.stat().st_size / (1024**2)
print(f"Adapter Size: {size_mb:.2f} MB")
assert size_mb < 5
