"""The models that we compare, from the simplest to the most complex.

They all work the same way: `fit(names, sectors)`, `predict_proba(names)` and `classes_`.
"""

import re

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.pipeline import make_pipeline

# "LIMITED" is in almost every name, so it says nothing.
LEGAL_FORMS = re.compile(
    r"\b(limited|ltd|llp|lp|plc|cic|c\.i\.c|uk|holdings?|group|company|co)\b\.?", re.IGNORECASE
)


def clean(name):
    return " ".join(LEGAL_FORMS.sub(" ", name.lower()).split())


def make_majority():
    """Always answer the most common sector: the score to beat."""
    return DummyClassifier(strategy="prior")


def make_letters():
    """Learn which groups of 2 to 5 letters go with each sector. "plumb" suggests construction."""
    return make_pipeline(
        HashingVectorizer(
            preprocessor=clean, analyzer="char_wb", ngram_range=(2, 5), n_features=2**18
        ),
        SGDClassifier(loss="log_loss", alpha=1e-6, max_iter=10, random_state=0, n_jobs=-1),
    )


def make_embeddings():
    """Turn each name into a vector that represents its meaning, then learn from the vectors."""
    return make_pipeline(Embedder(), LogisticRegression(max_iter=300))


MODELS = {"majority": make_majority, "letters": make_letters, "embeddings": make_embeddings}


class Embedder(TransformerMixin, BaseEstimator):
    """all-MiniLM-L6-v2, a small pretrained sentence model, run with ONNX."""

    REPOSITORY = "sentence-transformers/all-MiniLM-L6-v2"
    REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"  # fixed, so vectors never change
    BATCH_SIZE = 256

    def fit(self, names, sectors=None):
        self.is_fitted_ = True  # nothing to learn: it is already trained
        return self

    def transform(self, names):
        from huggingface_hub import hf_hub_download
        from onnxruntime import InferenceSession
        from tokenizers import Padding, Tokenizer, Truncation

        def download(file):
            return hf_hub_download(self.REPOSITORY, file, revision=self.REVISION)

        tokenizer = Tokenizer.from_file(download("tokenizer.json"))
        tokenizer.truncation = Truncation(32)
        tokenizer.padding = Padding()
        tokenizer = tokenizer.compile()
        session = InferenceSession(download("onnx/model.onnx"))

        names = [clean(name) for name in names]
        batches = [
            self.embed(tokenizer, session, names[start : start + self.BATCH_SIZE])
            for start in range(0, len(names), self.BATCH_SIZE)
        ]
        return np.vstack(batches)

    def embed(self, tokenizer, session, names):
        encoded = tokenizer.encode_batch(names)
        mask = np.array([item.attention_mask for item in encoded])
        tokens = session.run(
            None,
            {
                "input_ids": np.array([item.ids for item in encoded]),
                "attention_mask": mask,
                "token_type_ids": np.zeros_like(mask),
            },
        )[0]
        mask = mask[:, :, None]
        vectors = (tokens * mask).sum(axis=1) / mask.sum(axis=1)
        return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
