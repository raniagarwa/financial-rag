"""Tokenizer shared by the index builder (ingestion) and the query side. numpy-free, dependency-free."""
import re

_TOKEN = re.compile(r"[a-z]+|\d+(?:[.,]\d+)*")
STOP = frozenset("""a an the of for to in on at by and or is are was were be been it its this that these those
with as from what which who whom how much many do does did has have had can could would should will shall
please tell me give show list st nd rd th between""".split())


def _stem(w: str) -> str:
    """Very light plural stemming so 'liabilities' matches 'liability' and 'assets' matches 'asset'."""
    if len(w) > 4 and w.endswith("ies"):
        return w[:-3] + "y"
    if len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
        return w[:-1]
    return w


def tokenize(text: str):
    out = []
    for t in _TOKEN.findall(text.lower()):
        if t[0].isdigit():
            out.append(t)                       # keep every number: figures are the answers
        elif t not in STOP and len(t) > 1:
            out.append(_stem(t))
    return out


def with_bigrams(tokens):
    """Unigrams + adjacent pairs ('total_liability'): lets keyword search reward exact financial phrases."""
    return tokens + [a + "_" + b for a, b in zip(tokens, tokens[1:])]
