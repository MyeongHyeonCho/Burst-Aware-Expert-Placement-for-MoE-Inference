"""Rebuild and verify a fixed workload without overwriting the supplied prompts."""

import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

from tokenizers import Tokenizer


ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / ".work"
SOURCES = {
    "math": (
        "sources/gsm8k.jsonl",
        "https://raw.githubusercontent.com/openai/grade-school-math/"
        "3101c7d5072418e28b9008a6636bde82a006892c/grade_school_math/data/train.jsonl",
        "17f347dc51477c50d4efb83959dbb7c56297aba886e5544ee2aaed3024813465",
    ),
    "code": (
        "sources/mbpp.jsonl",
        "https://raw.githubusercontent.com/google-research/google-research/"
        "f82046ba5aabbbb427dbfd38a254d26bff08b533/mbpp/mbpp.jsonl",
        "ccf64ceae9c5403bf50a044cb6d505bfd2a2963ee58338ba268fd65beab92a9f",
    ),
}
TOKENIZER = (
    "model/tokenizer.json",
    "https://huggingface.co/allenai/OLMoE-1B-7B-0924/resolve/"
    "6d84c48581ece794365f2b8e9cfb043c68ade9c5/tokenizer.json",
    "a094266ac6c4982efba277bc251349a5a6d6ad37efb39a2a90f53d8be2a40a40",
)
LENGTH = 24
PER_DOMAIN = 256


def fetch(name, url, sha):
    """Keep downloads local and validate even cached files."""
    path = WORK / name
    if path.exists():
        data = path.read_bytes()
    else:
        with urlopen(url, timeout=120) as f:
            data = f.read()
    if hashlib.sha256(data).hexdigest() != sha:
        raise ValueError(f"SHA-256 mismatch for {path}")
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    return data


def candidates(domain):
    for line, raw in enumerate(fetch(*SOURCES[domain]).splitlines(), 1):
        row = json.loads(raw)
        if domain == "math":
            yield f"gsm8k:train:{line}", row["question"], row["question"]
        elif 601 <= row["task_id"] <= 974:
            yield f"mbpp:train:{row['task_id']}", row["text"], row["code"]


def build():
    tokenizer = Tokenizer.from_str(fetch(*TOKENIZER).decode())
    special = {i for i, t in tokenizer.get_added_tokens_decoder().items() if t.special}
    special.update(tokenizer.token_to_id(t) for t in ("<|padding|>", "<|endoftext|>"))
    rows, questions, prefixes = [], set(), set()
    for domain in SOURCES:
        start = len(rows)
        # A fixed hash order avoids depending on library-specific RNGs or file order.
        ordered = sorted(candidates(domain), key=lambda x: hashlib.sha256(x[0].encode()).digest())
        for source_id, question, prompt in ordered:
            key = " ".join(question.casefold().split())
            text = prompt.strip().replace("\r\n", "\n")
            ids = tokenizer.encode(text, add_special_tokens=False).ids[:LENGTH]
            prefix = tuple(ids)
            if len(ids) != LENGTH or special.intersection(ids):
                continue
            if key in questions or prefix in prefixes:
                continue
            questions.add(key)
            prefixes.add(prefix)
            rows.append(dict(id=len(rows), domain=domain, tokens=ids, source_id=source_id))
            if len(rows) == start + PER_DOMAIN:
                break
        if len(rows) != start + PER_DOMAIN:
            raise ValueError(f"Not enough eligible prompts for {domain}")
    return b"".join((json.dumps(row, separators=(",", ":")) + "\n").encode() for row in rows)


if __name__ == "__main__":
    payload = build()
    dest = WORK / "prompts.jsonl"
    dest.write_bytes(payload)
    if payload != (ROOT / "data/prompts.jsonl").read_bytes():
        raise SystemExit("Rebuilt prompts differ from data/prompts.jsonl")
    print("PASS: 512 identical prompts", hashlib.sha256(payload).hexdigest())
