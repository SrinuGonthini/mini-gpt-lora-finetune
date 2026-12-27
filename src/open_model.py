import json
import time
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
torch.manual_seed(1337)

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float32)

model.eval()

n_params = sum(p.numel() for p in model.parameters())

print(
    f"{MODEL_ID}: {n_params:,} parameters; my mini-gpt had 209,729 about {n_params // 209_729:,} times fewer"
)

print("Hidden Size:", model.config.hidden_size)
print("Transfomer Layer:", model.config.num_hidden_layers)
print("Attention Layer:", model.config.num_attention_heads)
print("key/value heads:", model.config.num_key_value_heads)
print("vocab size:", model.config.vocab_size)

assert n_params > 100_000_000 and not model.training

samples = [
    "hello world",
    "The quick brown fox jumps over the lazy dog.",
    "naive cafe resume",
    "12345 + 67890 = 80235",
]

for s in samples:
    ids = tokenizer.encode(s)
    tokens = tokenizer.convert_ids_to_tokens(ids)

    print(f"\n TEXT {s}")
    print(f"number of tokens: {len(ids)}")
    print(f"Token_IDs: {ids}")
    print(f"Tokens: {tokens}")

    assert tokenizer.decode(ids) == s

print(f"Vocab size: {tokenizer.vocab_size}")
print(f"special tokens: {tokenizer.special_tokens_map}")
print(f"All special tokens: {tokenizer.all_special_tokens}")

messages = [{"role": "user", "content": "what is LoRA"}]

prompt = tokenizer.apply_chat_template(
    messages, tokenize=False, add_generation_prompt=True
)

print(f"\nChat prompt")
print(prompt)

prompts = [
    "What is a neural network?",
    "Explain overfitting in one paragraph.",
    "What does a learning rate do?",
    "Why is accuracy a poor metric for imbalanced data?",
    "Summarise what LoRA does in two sentences.",
]


@torch.no_grad()
def answer(prompt, do_sample=False, temperature=0.7, max_new_tokens=150):
    messages = [{"role": "user", "content": prompt}]

    chat_prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer(chat_prompt, return_tensors="pt", add_special_tokens=False)

    model.eval()

    start = time.perf_counter()

    generation_kwargs = {
        "max_new_tokens": max_new_tokens,
        "do_sample": do_sample,
        "pad_token_id": tokenizer.pad_token_id or tokenizer.eos_token_id,
    }

    if do_sample:
        generation_kwargs["temperature"] = temperature

    outputs = model.generate(**inputs, **generation_kwargs)

    elapsed = time.perf_counter() - start

    prompt_length = inputs["input_ids"].shape[1]
    new_tokens = outputs[0, prompt_length:]

    text = tokenizer.decode(new_tokens, skip_special_tokens=True)

    return text, len(new_tokens), elapsed


greedy_answers = []
for prompt in prompts:
    text, n_tokens, seconds = answer(prompt, do_sample=False)

    speed = n_tokens / seconds if seconds > 0 else 0
    print(f"\nPrompt: {prompt}")
    print(f"Answer: {text}")
    print(f"Tokens generated: {n_tokens}")
    print(f"Time: {seconds:.2f} seconds")
    print(f"speed: {speed:.2f} tokens/sec")
    greedy_answers.append(text)

baseline = {"model": MODEL_ID, "prompts": prompts, "greedy_answers": greedy_answers}

output_path = ROOT / "reports" / "baseline_answers.json"
output_path.parent.mkdir(parents=True, exist_ok=True)
output_path.write_text(json.dumps(baseline, indent=2))

answer1, _, _ = answer(prompts[0], do_sample=False)
answer2, _, _ = answer(prompts[0], do_sample=False)

assert answer1 == answer2
print("Greedy ouputs are identical!")

torch.manual_seed(42)

text1, _, _ = answer(prompts[0], do_sample=True, temperature=0.7)
torch.manual_seed(1337)
text2, _, _ = answer(prompts[0], do_sample=True, temperature=0.7)

print(f"seed 42:")
print(text1)
print(f"\nseed 1337:")
print(text2)

linear_names = {}

for name, module in model.named_modules():
    if isinstance(module, torch.nn.Linear):
        layer_name = name.split(".")[-1]
        linear_names.setdefault(layer_name, []).append(module)

for name, modules in linear_names.items():
    example = modules[0]

    print(
        f"{name}", f"count = {len(modules)}", f"shape = {tuple(example.weight.shape)}"
    )

r = 8
targets = ["q_proj", "v_proj"]
lora_params = 0
for name in targets:
    for module in linear_names.get(name, []):
        lora_params += r * (module.in_features + module.out_features)

print(
    f"LoRA r={r} on {targets}",
    f"{lora_params:,} trainable parameters="
    f"{100 * lora_params / n_params:.3f}% of the model",
)

assert 0 < lora_params < 0.02 * n_params
