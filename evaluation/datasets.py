"""Question pairs with a label: do both questions have the same meaning?

- Quora: real questions from Quora, labelled by people. Some labels are wrong.
- PAWS: sentences built to be tricky, with nearly the same words.
- Medical: patient questions, each rewritten by doctors. Never used for tuning.
- Hard pairs: 40 pairs written by hand for this project.

The public datasets are downloaded and not stored in Git, because they have their own licences.
"""

import json
import random
from dataclasses import dataclass
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

HARD_PAIRS_FILE = Path(__file__).parent / "data" / "hard_pairs.json"
SEED = 42  # The same seed gives the same sample, so the results can be repeated.


@dataclass(frozen=True)
class Pair:
    a: str
    b: str
    same: bool


def _download(repo: str, file: str, revision: str) -> list[dict]:
    # A fixed revision makes sure the data does not change under our feet.
    path = hf_hub_download(repo, file, repo_type="dataset", revision=revision)
    return pq.read_table(path).to_pylist()


def split_without_overlap(
    pairs: list[Pair], tune_size: int, test_size: int
) -> tuple[list[Pair], list[Pair]]:
    """Two groups that share no question, so the test really uses unseen questions."""
    pairs = pairs.copy()
    random.Random(SEED).shuffle(pairs)
    tune = pairs[:tune_size]
    seen = {question for pair in tune for question in (pair.a, pair.b)}
    test = [p for p in pairs[tune_size:] if p.a not in seen and p.b not in seen]
    return tune, test[:test_size]


QUORA_REVISION = "bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c"


def _load_quora_file(file: str) -> list[Pair]:
    rows = _download("nyu-mll/glue", f"qqp/{file}", QUORA_REVISION)
    return [Pair(r["question1"], r["question2"], r["label"] == 1) for r in rows]


def load_quora(tune_size: int, test_size: int) -> tuple[list[Pair], list[Pair]]:
    pairs = _load_quora_file("validation-00000-of-00001.parquet")
    return split_without_overlap(pairs, tune_size, test_size)


def load_quora_large() -> list[Pair]:
    """364,000 other pairs. Here many questions appear in 5 or more wordings."""
    return _load_quora_file("train-00000-of-00001.parquet")


def load_paws(size: int) -> list[Pair]:
    rows = _download(
        "google-research-datasets/paws",
        "labeled_final/validation-00000-of-00001.parquet",
        "161ece9501cf0a11f3e48bd356eaa82de46d6a09",
    )
    random.Random(SEED).shuffle(rows)
    return [Pair(r["sentence1"], r["sentence2"], r["label"] == 1) for r in rows[:size]]


def load_medical(size: int) -> list[Pair]:
    rows = _download(
        "curaihealth/medical_questions_pairs",
        "data/train-00000-of-00001.parquet",
        "d91d9da9b2a843fc09ab9d48568d2a93bf58bd0d",
    )
    random.Random(SEED).shuffle(rows)
    return [
        Pair(r["question_1"], r["question_2"], r["label"] == 1) for r in rows[:size]
    ]


def load_hard_pairs() -> list[Pair]:
    rows = json.loads(HARD_PAIRS_FILE.read_text(encoding="utf-8"))
    return [Pair(r["a"], r["b"], r["same"]) for r in rows]
