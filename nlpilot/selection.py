"""Hybrid tool selection over a large catalog.

1. semantic similarity  : TF-IDF on word + character n-grams (or embeddings if provided)
2. graph expansion      : neighbours of the top hits in the tool relation graph (networkx)
3. LLM reranking        : optional, the LLM orders the shortlist given the request
"""
from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter
from typing import Callable

import networkx as nx
import numpy as np

from .catalog import Catalog
from .llm import LLM, parse_json


def norm(text: str) -> str:
    t = unicodedata.normalize("NFKD", text.lower())
    return "".join(c for c in t if not unicodedata.combining(c))


def _features(text: str) -> list[str]:
    t = norm(text)
    words = re.findall(r"[a-z0-9]+", t)
    grams = [f"#{w[i:i + 4]}" for w in words if len(w) > 3 for i in range(len(w) - 3)]
    return words + grams


class TfidfIndex:
    def __init__(self, docs: list[str]) -> None:
        feats = [Counter(_features(d)) for d in docs]
        df = Counter(f for c in feats for f in c)
        self.vocab = {f: i for i, f in enumerate(df)}
        n = len(docs)
        self.idf = np.array([math.log((1 + n) / (1 + df[f])) + 1 for f in self.vocab])
        self.mat = np.vstack([self._vec(c) for c in feats])

    def _vec(self, c: Counter) -> np.ndarray:
        v = np.zeros(len(self.vocab))
        for f, k in c.items():
            if f in self.vocab:
                v[self.vocab[f]] = (1 + math.log(k)) * self.idf[self.vocab[f]]
        nrm = np.linalg.norm(v)
        return v / nrm if nrm else v

    def query(self, text: str) -> np.ndarray:
        return self.mat @ self._vec(Counter(_features(text)))


class ToolSelector:
    def __init__(self, catalog: Catalog, llm: LLM | None = None,
                 embed: Callable[[list[str]], np.ndarray] | None = None,
                 graph_decay: float = 0.5) -> None:
        self.catalog = catalog
        self.names = [t.name for t in catalog]
        docs = [t.text() for t in catalog]
        self.embed = embed
        if embed:
            e = embed(docs)
            self.emb = e / np.linalg.norm(e, axis=1, keepdims=True)
        self.index = TfidfIndex(docs)
        self.graph = nx.Graph()
        self.graph.add_nodes_from(self.names)
        for t in catalog:
            for r in t.related:
                if r in catalog.tools:
                    self.graph.add_edge(t.name, r)
            if t.compensate and t.compensate in catalog.tools:
                self.graph.add_edge(t.name, t.compensate)
        self.llm = llm
        self.decay = graph_decay

    def semantic(self, request: str) -> dict[str, float]:
        s = self.index.query(request)
        if self.embed:
            q = self.embed([request])[0]
            s = 0.5 * s + 0.5 * (self.emb @ (q / np.linalg.norm(q)))
        return dict(zip(self.names, map(float, s)))

    def select(self, request: str, k: int = 5, seeds: int = 3) -> list[tuple[str, float]]:
        scores = self.semantic(request)
        top = sorted(scores, key=scores.get, reverse=True)[:seeds]
        expanded = dict(scores)
        for t in top:  # graph expansion: neighbours inherit part of the seed score
            for nb in self.graph.neighbors(t):
                expanded[nb] = max(expanded[nb], scores[t] * self.decay)
        short = sorted(expanded.items(), key=lambda x: x[1], reverse=True)[: max(k, 8)]
        if self.llm:
            short = self._rerank(request, short)
        return short[:k]

    def _rerank(self, request: str, short: list[tuple[str, float]]) -> list[tuple[str, float]]:
        listing = "\n".join(f"- {n}: {self.catalog.get(n).description}" for n, _ in short)
        sys = "Tu classes des outils logiciels par pertinence. Réponds en JSON: {\"ranking\": [noms]}."
        try:
            out, _ = self.llm.complete(sys, f"Demande: {request}\nOutils:\n{listing}", json_mode=True)
            order = [n for n in parse_json(out)["ranking"] if n in dict(short)]
        except Exception:
            return short
        rest = [x for x in short if x[0] not in order]
        base = dict(short)
        return [(n, base[n]) for n in order] + rest
