import json
import random
import re
from transformers import AutoTokenizer
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
random.seed(1337)

RAW = ROOT / "data" / "qa_raw.jsonl"
TEST = ROOT / "data" / "test_questions.json"
MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"

rows = [
    json.loads(line)
    for line in RAW.read_text(encoding="utf-8").splitlines()
    if line.strip()
]
print(f"{len(rows)} raw examples")


def normalise(text):
    return re.sub(r"[^a-z0-9 ]", "", text.lower()).strip()


def words(text):
    return set(normalise(text).split())


def jaccard(a, b):
    a, b = words(a), words(b)
    return len(a & b) / len(a | b) if a | b else 0.0


for i, r in enumerate(rows):
    assert {"topic", "question", "answer"} <= set(r)
    assert 5 < (len(r["question"])) <= 200
    assert 20 < (len(r["answer"])) <= 600
    assert r["answer"].endswith((".", "!", "?"))

seen = set()
unique_rows = []

for row in rows:
    question = normalise(row["question"])

    if question not in seen:
        seen.add(question)
        unique_rows.append(row)

removed = len(rows) - len(unique_rows)

print(f"Duplicate questions removed: {removed}")

test_questions = json.loads(TEST.read_text(encoding="utf-8"))
assert len(test_questions) == 20

leaky = []
clean_rows = []

for row in unique_rows:
    question = row["question"]

    is_leaky = False
    for test_question in test_questions:
        similarity = jaccard(question, test_question)

        if similarity >= 0.8:
            print(f"Training question {question}")
            print(f"Test question {test_question}")
            print(f"similarity {similarity}")

            leaky.append(row)
            is_leaky = True
            break
    if not is_leaky:
        clean_rows.append(row)

print(f"Leaky rows removed {len(leaky)}")
print(f"Remaining training examples {len(clean_rows)}")

unique_rows = clean_rows

leaky = [
    (row["question"], test_question)
    for row in unique_rows
    for test_question in test_questions
    if jaccard(row["question"], test_question) >= 0.8
]
assert not leaky

by_topic = defaultdict(list)
for r in unique_rows:
    by_topic[r["topic"]].append(r)

for topic, examples in sorted(by_topic.items()):
    print(f"{topic}: {len(examples)}")

avg_question_len = sum(len(r["question"].split()) for r in unique_rows) / len(
    unique_rows
)

print(f"Average question length {avg_question_len:.2f} words")

avg_answer_len = sum(len(r["answer"].split()) for r in unique_rows) / len(unique_rows)

print(f"Average answer length {avg_answer_len:.2f} words")

shortest = min(unique_rows, key=lambda r: len(r["answer"].split()))

longest = max(unique_rows, key=lambda r: len(r["answer"].split()))

print("\nShortest Answer")
print(shortest["answer"])
print("Words: ", len(shortest["answer"].split()))

print("\nLongest Answer")
print(longest["answer"])
print("Words: ", len(longest["answer"].split()))

assert 200 <= len(unique_rows) <= 500

assert all(len(v) >= 3 for v in by_topic.values())

train = []
val = []

for topic, rows in sorted(by_topic.items()):
    shuffled = rows.copy()
    random.shuffle(shuffled)

    n_val = max(1, round(len(shuffled) * 0.1))

    train.extend(shuffled[n_val:])
    val.extend(shuffled[:n_val])

random.shuffle(train)
random.shuffle(val)


def to_chat(r):
    return {
        "messages": [
            {"role": "user", "content": r["question"]},
            {"role": "assistant", "content": r["answer"]},
        ]
    }


def save_jsonl(pth, rows):
    pth.parent.mkdir(parents=True, exist_ok=True)
    with pth.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(to_chat(row), ensure_ascii=False) + "\n")


q = lambda ex: ex["question"]
a = lambda ex: ex["answer"]


def token_length(example):
    messages = to_chat(example)["messages"]
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=False
    )
    token_ids = tokenizer(text, add_special_tokens=False)["input_ids"]

    return len(token_ids)


save_jsonl(ROOT / "data" / "train.jsonl", train)
save_jsonl(ROOT / "data" / "val.jsonl", val)

stats = {
    "total": len(train) + len(val),
    "train": {"count": len(train), "topics": dict(Counter(r["topic"] for r in train))},
    "val": {"count": len(val), "topics": dict(Counter(r["topic"] for r in val))},
}

stats_pth = ROOT / "reports" / "dataset_stats.json"
stats_pth.parent.mkdir(parents=True, exist_ok=True)
stats_pth.write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")

assert train and val

assert len(train) + len(val) == len(unique_rows)

print(f"Training Examples: {len(train)}")
print(f"Validation Examples: {len(val)}")
print(f"Total Examples: {len(unique_rows)}")

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

token_len = [token_length(ex) for ex in train]


mean_len = sum(token_len) / len(token_len)
max_len = max(token_len)

assert 0 < max_len <= 512

above_256 = sum(tok_len > 256 for tok_len in token_len)
share_above_256 = above_256 / len(token_len)

print(f"Mean token lengths: {mean_len:.4f}")
print(f"Maximum token lengths: {max_len}")
print(f"Examples above 256 tokens: {above_256}")
print(f"Share above 256 tokens: {share_above_256}")
