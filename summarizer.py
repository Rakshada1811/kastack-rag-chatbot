"""
summarizer.py
Generates summaries for topic segments and 100-message checkpoints.

Strategy: Extractive summarization using TF-IDF sentence scoring.
  - No large LLM needed — works entirely offline
  - Scores each sentence by its TF-IDF weight
  - Picks top-K sentences as the summary
  - Also adds a keyword-based topic label

This is fast, lightweight, and deterministic.
"""

import re
import math
from typing import List
from collections import Counter

from data_processor import Message


# Common stopwords to ignore during TF-IDF scoring
STOPWORDS = set([
    "i", "me", "my", "myself", "we", "our", "you", "your", "he", "she",
    "it", "they", "them", "this", "that", "these", "those", "is", "are",
    "was", "were", "be", "been", "have", "has", "had", "do", "does", "did",
    "will", "would", "could", "should", "may", "might", "can", "a", "an",
    "the", "and", "but", "or", "so", "because", "if", "then", "than",
    "to", "of", "in", "on", "at", "for", "with", "about", "like", "from",
    "by", "up", "out", "what", "how", "when", "where", "who", "which",
    "not", "no", "just", "get", "got", "also", "too", "very", "really",
    "as", "its", "into", "there", "here", "some", "any", "all", "one",
    "yeah", "yes", "okay", "ok", "oh", "well", "know", "think", "love",
    "sure", "great", "good", "nice", "cool", "sounds", "lot", "go", "going"
])


def tokenize(text: str) -> List[str]:
    """Lowercase and split into words, removing punctuation."""
    return [w for w in re.findall(r'\b[a-z]+\b', text.lower()) if w not in STOPWORDS and len(w) > 2]


def tfidf_scores(sentences: List[str]) -> List[float]:
    """Score each sentence by average TF-IDF of its words."""
    if not sentences:
        return []

    # Build document-level word frequency (each sentence = one doc)
    doc_tokens = [tokenize(s) for s in sentences]
    N = len(sentences)

    # IDF: log(N / df)
    df = Counter()
    for tokens in doc_tokens:
        for word in set(tokens):
            df[word] += 1

    idf = {word: math.log((N + 1) / (count + 1)) for word, count in df.items()}

    scores = []
    for tokens in doc_tokens:
        if not tokens:
            scores.append(0.0)
            continue
        tf = Counter(tokens)
        total = sum(tf.values())
        score = sum((tf[w] / total) * idf.get(w, 0) for w in tf)
        scores.append(score)

    return scores


def extract_keywords(messages: List[Message], top_n: int = 5) -> List[str]:
    """Extract most frequent non-stopword content words from messages."""
    all_words = []
    for m in messages:
        all_words.extend(tokenize(m.text))
    freq = Counter(all_words)
    return [w for w, _ in freq.most_common(top_n)]


def summarize_messages(messages: List[Message], max_sentences: int = 4) -> str:
    """
    Extractive summary of a list of messages.
    Returns a readable paragraph-style summary.
    """
    if not messages:
        return "No messages in this segment."

    # Build sentences: each message is one "sentence"
    sentences = [f"{m.speaker}: {m.text}" for m in messages]

    if len(sentences) <= max_sentences:
        return " | ".join(sentences)

    scores = tfidf_scores([m.text for m in messages])

    # Rank and pick top sentences, but preserve original order
    ranked = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)
    top_indices = sorted([idx for idx, _ in ranked[:max_sentences]])

    selected = [sentences[i] for i in top_indices]
    keywords = extract_keywords(messages, top_n=4)

    summary = " ".join(selected)
    keyword_str = ", ".join(keywords)
    return f"[Keywords: {keyword_str}] {summary}"


def label_topic(messages: List[Message]) -> str:
    """Generate a short topic label from the top keywords."""
    keywords = extract_keywords(messages, top_n=3)
    if keywords:
        return " / ".join(keywords).title()
    return "General Conversation"


if __name__ == "__main__":
    from data_processor import load_all_messages
    msgs = load_all_messages("/mnt/user-data/uploads/conversations.csv")
    sample = msgs[:30]
    print("Summary:", summarize_messages(sample))
    print("Label:", label_topic(sample))
