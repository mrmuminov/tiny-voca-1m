"""Uzbek front end behind the interface the rest of tiny-voca expects.

The original module drove eSpeak NG or dizione for English. Here the only
phonemizer is ``tiny_voca_uz.frontend`` (normalizer + rule-based G2P + stress
lexicon); this file re-exports its symbol table and functions under the names
used by annotation, training, inference and export, so those modules stay
close to upstream.

Token layout is unchanged: <bos>, phonemes, <sp> between words, punctuation
tokens that may carry pauses, <eos>. Stress is a parallel 0/1 feature.
"""

import hashlib
import json
from pathlib import Path

from .frontend.phonemizer import NothingToPronounce, Phonemized, phonemize, tokenize
from .symbols import (BOS, EOS, PAD, PHONE_IDS, PHONES, PUNCTUATION, SP, SPECIALS, STRESS_LEVELS, SYMBOL_TO_ID, SYMBOLS,
                      UNK, VOWELS)

FRONTEND_VERSION = 1
FRONTENDS = ("uz",)
FRONTEND_VARIABLE = "TINY_VOCA_FRONTEND"
PHONE_SET = frozenset(PHONES)
VOWEL_SET = frozenset(VOWELS)
VOICELESS = frozenset(("p", "t", "k", "q", "ʔ", "f", "s", "ʃ", "χ", "h", "tʃ", "ts"))

__all__ = ["BOS", "EOS", "PAD", "SP", "UNK", "SPECIALS", "PUNCTUATION", "PHONES", "VOWELS", "SYMBOLS", "SYMBOL_TO_ID",
           "PHONE_IDS", "PHONE_SET", "VOWEL_SET", "VOICELESS", "STRESS_LEVELS", "FRONTEND_VERSION", "FRONTENDS",
           "FRONTEND_VARIABLE", "NothingToPronounce", "Phonemized", "phonemize", "tokenize", "is_phone", "frontend",
           "set_frontend", "frontend_identity", "frontend_runtime", "frontend_fingerprint"]

_SOURCES = [Path(__file__).with_name("symbols.py")] + sorted((Path(__file__).parent / "frontend").glob("*.py"))


def frontend():
    return FRONTENDS[0]


def set_frontend(name):
    if name not in FRONTENDS:
        raise ValueError(f"front end must be one of {FRONTENDS}, not {name!r}")


def _source_digest():
    digest = hashlib.sha256()
    for path in _SOURCES:
        if path.name != "__main__.py":
            digest.update(path.name.encode())
            digest.update(path.read_bytes())
    return digest.hexdigest()


def frontend_identity():
    """What determines the tokens: the inventory and the exact front-end code."""
    return {"frontend_version": FRONTEND_VERSION, "phonemizer": "tiny_voca_uz.frontend", "symbols": list(SYMBOLS),
            "source": _source_digest()}


def frontend_runtime():
    return {"phonemizer": _source_digest()}


def frontend_fingerprint():
    return hashlib.sha256(json.dumps(frontend_identity(), sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def is_phone(token_ids):
    """Boolean list helper: tokens that must be realised as audio."""
    return [int(i) in PHONE_IDS for i in token_ids]
