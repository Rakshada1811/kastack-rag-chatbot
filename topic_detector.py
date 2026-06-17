"""
topic_detector.py
Detects topic changes using cosine similarity between sliding windows of messages.

Approach:
  - Embed every message using sentence-transformers (all-MiniLM-L6-v2)
  - Use a sliding window of W messages; compute average embedding per window
  - Compare consecutive windows: if cosine similarity < THRESHOLD → topic change
  - Each topic segment gets a start/end message index and a text summary

This is purely local — no external API needed.
"""

import numpy as np
from typing import List, Tuple
from dataclasses import dataclass, field

from data_processor import Message


WINDOW_SIZE = 8          # messages per window for topic boundary detection
TOPIC_THRESHOLD = 0.55   # cosine similarity below this = topic change
MIN_SEGMENT_SIZE = 5     # minimum messages before allowing a new topic split


@dataclass
class TopicSegment:
    topic_id: int
    start_idx: int           # global_index of first message
    end_idx: int             # global_index of last message
    messages: List[Message] = field(default_factory=list)
    summary: str = ""


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))


def avg_embedding(embeddings: np.ndarray) -> np.ndarray:
    return np.mean(embeddings, axis=0)


def detect_topics(messages: List[Message], model) -> List[TopicSegment]:
    """
    Process messages chronologically and split into topic segments.
    Returns list of TopicSegment objects in order.
    """
    print(f"[TopicDetector] Embedding {len(messages)} messages...")
    texts = [f"{m.speaker}: {m.text}" for m in messages]

    # Batch embed all messages (efficient)
    embeddings = model.encode(texts, batch_size=256, show_progress_bar=True,
                               convert_to_numpy=True, normalize_embeddings=True)

    segments = []
    topic_id = 1
    seg_start = 0
    current_msgs = [messages[0]]

    i = WINDOW_SIZE
    while i < len(messages):
        # Window before and after position i
        before_start = max(0, i - WINDOW_SIZE)
        after_end = min(len(messages), i + WINDOW_SIZE)

        emb_before = avg_embedding(embeddings[before_start:i])
        emb_after = avg_embedding(embeddings[i:after_end])

        sim = cosine_similarity(emb_before, emb_after)
        segment_len = i - seg_start

        if sim < TOPIC_THRESHOLD and segment_len >= MIN_SEGMENT_SIZE:
            # Topic boundary detected
            seg_msgs = messages[seg_start:i]
            seg = TopicSegment(
                topic_id=topic_id,
                start_idx=messages[seg_start].global_index,
                end_idx=messages[i - 1].global_index,
                messages=seg_msgs
            )
            segments.append(seg)
            topic_id += 1
            seg_start = i
            i += WINDOW_SIZE  # skip ahead to avoid too-close boundaries
        else:
            i += 1

    # Last segment
    if seg_start < len(messages):
        seg_msgs = messages[seg_start:]
        seg = TopicSegment(
            topic_id=topic_id,
            start_idx=messages[seg_start].global_index,
            end_idx=messages[-1].global_index,
            messages=seg_msgs
        )
        segments.append(seg)

    print(f"[TopicDetector] Detected {len(segments)} topic segments")
    return segments, embeddings


if __name__ == "__main__":
    from data_processor import load_all_messages
    msgs = load_all_messages("/mnt/user-data/uploads/conversations.csv")
    model = SentenceTransformer("all-MiniLM-L6-v2")
    segments, _ = detect_topics(msgs[:500], model)
    for s in segments:
        print(f"Topic {s.topic_id}: msgs {s.start_idx}–{s.end_idx} ({len(s.messages)} messages)")
