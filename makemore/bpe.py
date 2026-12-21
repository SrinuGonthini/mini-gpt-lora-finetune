from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
text = (ROOT / "data" / "text-tokenizer.txt").read_text(encoding="utf-8")

ids = list(text.encode("utf-8"))


print(f"{len(text)} characters, {len(ids)} bytes")

# PART A: Counting and merging


def get_stats(ids):
    counts = {}
    for pair in zip(ids, ids[1:]):
        counts[pair] = counts.get(pair, 0) + 1
    return counts


# stats = get_stats(ids)
# print(sorted(((v,k) for k,v in stats.items()), reverse=True))
# top_pair = max(stats , key=stats.get)
# top_pair


def merge(ids, pair, idx):
    new_ids = []
    i = 0
    while i < len(ids):
        if i < len(ids) - 1 and ids[i] == pair[0] and ids[i + 1] == pair[1]:
            new_ids.append(idx)
            i += 2
        else:
            new_ids.append(ids[i])
            i += 1
    return new_ids


assert merge([5, 6, 6, 7, 8, 6, 6], (6, 6), 99) == [5, 99, 7, 8, 99]
assert merge([1, 2, 3], (9, 9), 100) == [1, 2, 3]

# PART B: Training: learn the merges

VOCAB_SIZE = 512


def train_bpe(ids, vocab_size):
    merges = {}
    vocab = {i: bytes([i]) for i in range(256)}
    for i in range(vocab_size - 256):
        stats = get_stats(ids)
        if not stats:
            break
        pair = max(stats, key=stats.get)
        new_id = 256 + i
        ids = merge(ids, pair, new_id)
        merges[pair] = new_id
        vocab[new_id] = vocab[pair[0]] + vocab[pair[1]]

    return merges, vocab


merges, vocab = train_bpe(ids, VOCAB_SIZE)
assert len(vocab) == VOCAB_SIZE

# PART C: Decode and Encode


def decode(ids, vocab):
    tokens = b"".join(vocab[idx] for idx in ids)
    text = tokens.decode("utf-8", errors="replace")
    return text


def encode(s, merges):
    tokens = list(s.encode("utf-8"))
    while len(tokens) >= 2:
        stats = get_stats(tokens)
        pair = min(stats, key=lambda p: merges.get(p, float("inf")))
        if pair not in merges:
            break
        idx = merges[pair]
        tokens = merge(tokens, pair, idx)
    return tokens


samples = [
    "hello world",
    "The quick brown fox jumps over the lazy dog.",
    "naive cafe resume",
    "12345 + 67890 = 80235",
    "",
    "caf\u00e9 \u4f60\u597d",
]
for s in samples:
    assert decode(encode(s, merges), vocab) == s

assert decode(encode(text[:5000], merges), vocab) == text[:5000]

tokens_all = encode(text, merges)

print(
    f"compression: {len(ids):,} bytes -> {len(tokens_all):,} tokens "
    f"({len(ids) / len(tokens_all):.2f} bytes per token)"
)

try:
    import tiktoken

    enc = tiktoken.get_encoding("gpt2")
    for s in samples[:5]:
        print(
            f"{s[:40]!r:46} mine {len(encode(s, merges)):3d} tokens | {len(enc.encode(s)):3d} tokens"
        )
except ImportError:
    print("tiktoken not installed")
