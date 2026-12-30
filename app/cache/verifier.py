"""L3 check: do two similar questions really ask the same thing?"""

import asyncio
import json

import numpy as np
import onnxruntime
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

# A fixed version, so the model cannot change without us noticing.
REVISION = "a150876415327c80daeff35ca6f68f5ed8cf5c24"
MODEL_FILE = "onnx/model_quint8_avx2.onnx"  # compressed (8-bit) version for CPUs
MAX_TOKENS = 512


class Verifier:
    """A cross-encoder: it reads both questions together, so it sees small differences.

    The model was trained to answer "if the first text is true, is the second one true
    too?" (entailment). Two questions mean the same if that holds in both directions.
    """

    def __init__(self, model_name: str, cache_dir: str, threads: int = 2) -> None:
        def download(file: str) -> str:
            return hf_hub_download(
                model_name, file, revision=REVISION, cache_dir=cache_dir
            )

        self.tokenizer = Tokenizer.from_file(download("tokenizer.json"))
        self.tokenizer.no_truncation()
        self.tokenizer.enable_padding(
            pad_id=self.tokenizer.token_to_id("[PAD]"), pad_token="[PAD]"
        )
        with open(download("config.json"), encoding="utf-8") as file:
            labels = json.load(file)["id2label"]
        # Look the position up by name. A wrong position would silently invert the answers.
        self.entailment = next(
            int(i) for i, name in labels.items() if name == "entailment"
        )

        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = threads
        self.session = onnxruntime.InferenceSession(download(MODEL_FILE), options)

    async def same_meaning(self, first: str, second: str) -> float:
        """0 = different questions, 1 = the same question."""
        # CPU work, so it runs in a thread, like the embeddings.
        [score] = await asyncio.to_thread(self.score_pairs, [(first, second)])
        return score

    def score_pairs(self, pairs: list[tuple[str, str]]) -> list[float]:
        both_directions = pairs + [(second, first) for first, second in pairs]
        encoded = self.tokenizer.encode_batch(both_directions)
        token_ids = np.array([e.ids for e in encoded], dtype=np.int64)
        if token_ids.shape[1] > MAX_TOKENS:
            # Too long to read completely. "Not sure" must count as "not the same".
            if len(pairs) == 1:
                return [0.0]
            return [score for pair in pairs for score in self.score_pairs([pair])]
        mask = np.array([e.attention_mask for e in encoded], dtype=np.int64)
        [logits] = self.session.run(
            None, {"input_ids": token_ids, "attention_mask": mask}
        )

        # Softmax: turn the raw scores into probabilities that add up to 1.
        powers = np.exp(logits - logits.max(axis=1, keepdims=True))
        entailment = (powers / powers.sum(axis=1, keepdims=True))[:, self.entailment]
        # Both directions must hold, so the weaker one decides.
        return np.minimum(entailment[: len(pairs)], entailment[len(pairs) :]).tolist()
