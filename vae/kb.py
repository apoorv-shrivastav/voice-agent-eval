"""The customer's help center: loading articles and retrieving the relevant one."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import yaml
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


@dataclass
class Article:
    id: str
    title: str
    body: str
    tool: str | None = None
    policy: bool = False
    sentences: list[str] = field(default_factory=list)


def load_kb(kb_dir: Path) -> list[Article]:
    articles = []
    for path in sorted(Path(kb_dir).glob("*.md")):
        raw = path.read_text()
        _, front, body = raw.split("---", 2)
        meta = yaml.safe_load(front)
        body = body.strip()
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", body) if s.strip()]
        articles.append(Article(meta["id"], meta["title"], body, meta.get("tool"),
                                bool(meta.get("policy")), sentences))
    if not articles:
        raise FileNotFoundError(f"no articles in {kb_dir}")
    return articles


def kb_as_text(articles: list[Article]) -> str:
    return "\n\n".join(f"## {a.title}\n{a.body}" for a in articles)


class Retriever:
    """TF-IDF retrieval over article titles and bodies (word + character n-grams,
    so it tolerates small ASR misspellings)."""

    def __init__(self, articles: list[Article]):
        self.articles = [a for a in articles if not a.policy]
        docs = [f"{a.title} {a.title} {a.body}" for a in self.articles]
        self.word = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words="english")
        self.char = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
        self.word_m = self.word.fit_transform(docs)
        self.char_m = self.char.fit_transform(docs)

    def search(self, query: str, k: int = 3) -> list[tuple[Article, float]]:
        scores = 0.5 * cosine_similarity(self.word.transform([query]), self.word_m)[0] \
            + 0.5 * cosine_similarity(self.char.transform([query]), self.char_m)[0]
        order = scores.argsort()[::-1][:k]
        return [(self.articles[i], float(scores[i])) for i in order]

    def best_sentences(self, article: Article, query: str, n: int = 2) -> list[str]:
        """The article sentences most similar to the query, kept in article order."""
        vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5)).fit(article.sentences + [query])
        sims = cosine_similarity(vec.transform([query]), vec.transform(article.sentences))[0]
        keep = sorted(sims.argsort()[::-1][:n])
        return [article.sentences[i] for i in keep]
