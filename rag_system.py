"""
rag_system.py
Core RAG system with:
  1. Topic Checkpoints — detected via cosine similarity (see topic_detector.py)
  2. 100-Message Checkpoints — independent, every 100 chronological messages
  3. FAISS vector retrieval — retrieve relevant chunks + topic summaries for a query

Architecture:
  - All message embeddings stored in FAISS index
  - Topic segment summaries also embedded and stored in separate FAISS index
  - Query → retrieve top-K topic summaries + top-K message chunks → combine for answer
"""

import json
import os
import pickle
import numpy as np
import faiss
from dataclasses import dataclass, field, asdict
from typing import List, Dict, Tuple

from local_embedder import get_embedder

from data_processor import Message, load_all_messages
from topic_detector import detect_topics, TopicSegment
from summarizer import summarize_messages, label_topic


CHECKPOINT_INTERVAL = 100   # messages per 100-msg checkpoint
TOP_K_TOPICS = 3            # how many topic summaries to retrieve
TOP_K_CHUNKS = 5            # how many message chunks to retrieve


@dataclass
class MessageCheckpoint:
    checkpoint_id: int
    start_idx: int
    end_idx: int
    summary: str
    message_count: int


@dataclass
class RAGSystem:
    model: object  # SentenceTransformer or LocalTFIDFEmbedder
    messages: List[Message] = field(default_factory=list)
    topic_segments: List[TopicSegment] = field(default_factory=list)
    msg_checkpoints: List[MessageCheckpoint] = field(default_factory=list)

    # FAISS indices
    msg_index: faiss.Index = None
    topic_index: faiss.Index = None

    msg_embeddings: np.ndarray = None
    topic_embeddings: np.ndarray = None
    topic_summaries: List[str] = field(default_factory=list)
    topic_labels: List[str] = field(default_factory=list)


def build_rag(csv_path: str, cache_dir: str = "./rag_cache") -> RAGSystem:
    """
    Full pipeline: load → embed → detect topics → build checkpoints → FAISS index.
    Results are cached to disk for fast reload.
    """
    os.makedirs(cache_dir, exist_ok=True)
    cache_file = os.path.join(cache_dir, "rag_state.pkl")

    model = get_embedder(use_local=os.environ.get("USE_LOCAL_EMBEDDER", "0") == "1")

    if os.path.exists(cache_file):
        print("[RAG] Loading from cache...")
        with open(cache_file, "rb") as f:
            state = pickle.load(f)
        rag = state["rag"]
        rag.model = model
        # Reload FAISS indices
        rag.msg_index = faiss.read_index(os.path.join(cache_dir, "msg.index"))
        rag.topic_index = faiss.read_index(os.path.join(cache_dir, "topic.index"))
        print(f"[RAG] Loaded: {len(rag.messages)} messages, "
              f"{len(rag.topic_segments)} topics, "
              f"{len(rag.msg_checkpoints)} msg-checkpoints")
        return rag

    # --- Step 1: Load messages ---
    messages = load_all_messages(csv_path)

    # --- Step 2: Detect topics + get embeddings ---
    # Pre-fit local embedder if needed (TF-IDF requires fit before encode)
    from local_embedder import LocalTFIDFEmbedder
    if isinstance(model, LocalTFIDFEmbedder):
        print("[RAG] Fitting local TF-IDF embedder on all messages...")
        model.fit([m.text for m in messages])

    topic_segments, msg_embeddings = detect_topics(messages, model)

    # --- Step 3: Summarize topic segments ---
    print("[RAG] Summarizing topic segments...")
    topic_summaries = []
    topic_labels = []
    for seg in topic_segments:
        seg.summary = summarize_messages(seg.messages, max_sentences=4)
        label = label_topic(seg.messages)
        seg_label = f"Topic {seg.topic_id}: {label} (msgs {seg.start_idx}–{seg.end_idx})"
        topic_labels.append(seg_label)
        topic_summaries.append(seg.summary)

    # --- Step 4: 100-message checkpoints ---
    print("[RAG] Building 100-message checkpoints...")
    msg_checkpoints = []
    ckpt_id = 1
    for start in range(0, len(messages), CHECKPOINT_INTERVAL):
        end = min(start + CHECKPOINT_INTERVAL, len(messages))
        chunk = messages[start:end]
        summary = summarize_messages(chunk, max_sentences=5)
        ckpt = MessageCheckpoint(
            checkpoint_id=ckpt_id,
            start_idx=messages[start].global_index,
            end_idx=messages[end - 1].global_index,
            summary=summary,
            message_count=len(chunk)
        )
        msg_checkpoints.append(ckpt)
        ckpt_id += 1
    print(f"[RAG] Created {len(msg_checkpoints)} message checkpoints")

    # --- Step 5: Build FAISS index for messages ---
    print("[RAG] Building FAISS message index...")
    dim = msg_embeddings.shape[1]
    msg_index = faiss.IndexFlatIP(dim)   # Inner product (embeddings are normalized)
    msg_index.add(msg_embeddings.astype(np.float32))

    # --- Step 6: Build FAISS index for topic summaries ---
    print("[RAG] Building FAISS topic index...")
    topic_embs = model.encode(topic_summaries, batch_size=64,
                               convert_to_numpy=True, normalize_embeddings=True)
    topic_index = faiss.IndexFlatIP(topic_embs.shape[1])
    topic_index.add(topic_embs.astype(np.float32))

    # --- Step 7: Assemble RAG object ---
    rag = RAGSystem(
        model=model,
        messages=messages,
        topic_segments=topic_segments,
        msg_checkpoints=msg_checkpoints,
        msg_index=msg_index,
        topic_index=topic_index,
        msg_embeddings=msg_embeddings,
        topic_embeddings=topic_embs,
        topic_summaries=topic_summaries,
        topic_labels=topic_labels,
    )

    # --- Step 8: Save cache ---
    print("[RAG] Saving cache...")
    faiss.write_index(msg_index, os.path.join(cache_dir, "msg.index"))
    faiss.write_index(topic_index, os.path.join(cache_dir, "topic.index"))
    rag_copy = RAGSystem(
        model=None,   # don't pickle the model
        messages=messages,
        topic_segments=topic_segments,
        msg_checkpoints=msg_checkpoints,
        msg_index=None,
        topic_index=None,
        msg_embeddings=msg_embeddings,
        topic_embeddings=topic_embs,
        topic_summaries=topic_summaries,
        topic_labels=topic_labels,
    )
    with open(cache_file, "wb") as f:
        pickle.dump({"rag": rag_copy}, f)

    print("[RAG] Build complete!")
    return rag


def retrieve(rag: RAGSystem, query: str, top_k_topics: int = TOP_K_TOPICS,
             top_k_chunks: int = TOP_K_CHUNKS) -> Dict:
    """
    Given a query, retrieve:
      - Top-K relevant topic summaries
      - Top-K relevant message chunks (with context)
    Returns a dict with both.
    """
    q_emb = rag.model.encode([query], convert_to_numpy=True,
                               normalize_embeddings=True).astype(np.float32)

    # Retrieve topic summaries
    t_scores, t_indices = rag.topic_index.search(q_emb, top_k_topics)
    retrieved_topics = []
    for score, idx in zip(t_scores[0], t_indices[0]):
        if idx < len(rag.topic_segments):
            seg = rag.topic_segments[idx]
            retrieved_topics.append({
                "label": rag.topic_labels[idx],
                "summary": rag.topic_summaries[idx],
                "score": float(score),
                "msg_range": f"{seg.start_idx}–{seg.end_idx}"
            })

    # Retrieve message chunks
    m_scores, m_indices = rag.msg_index.search(q_emb, top_k_chunks)
    retrieved_msgs = []
    for score, idx in zip(m_scores[0], m_indices[0]):
        if idx < len(rag.messages):
            msg = rag.messages[idx]
            # Add surrounding context (2 messages before/after)
            ctx_start = max(0, idx - 2)
            ctx_end = min(len(rag.messages), idx + 3)
            context = " | ".join(
                f"{rag.messages[i].speaker}: {rag.messages[i].text}"
                for i in range(ctx_start, ctx_end)
            )
            retrieved_msgs.append({
                "message": f"{msg.speaker}: {msg.text}",
                "context": context,
                "score": float(score),
                "global_idx": msg.global_index
            })

    return {
        "topic_results": retrieved_topics,
        "message_results": retrieved_msgs
    }


def generate_answer(rag: RAGSystem, query: str) -> str:
    """
    Simple answer generation: retrieve context and compose a human-readable response.
    """
    results = retrieve(rag, query)

    topic_context = "\n".join(
        f"• {r['label']}: {r['summary']}" for r in results["topic_results"]
    )
    msg_context = "\n".join(
        f"• {r['message']} (context: {r['context'][:120]}...)"
        for r in results["message_results"]
    )

    answer = (
        f"**Relevant Topic Segments:**\n{topic_context}\n\n"
        f"**Relevant Message Examples:**\n{msg_context}"
    )
    return answer


def export_checkpoints_json(rag: RAGSystem, out_path: str = "./checkpoints.json"):
    """Export all checkpoints to a JSON file for inspection."""
    data = {
        "topic_checkpoints": [
            {
                "topic_id": seg.topic_id,
                "label": rag.topic_labels[i],
                "start_idx": seg.start_idx,
                "end_idx": seg.end_idx,
                "message_count": len(seg.messages),
                "summary": seg.summary
            }
            for i, seg in enumerate(rag.topic_segments)
        ],
        "message_checkpoints": [
            {
                "checkpoint_id": ckpt.checkpoint_id,
                "start_idx": ckpt.start_idx,
                "end_idx": ckpt.end_idx,
                "message_count": ckpt.message_count,
                "summary": ckpt.summary
            }
            for ckpt in rag.msg_checkpoints
        ]
    }
    with open(out_path, "w") as f:
        json.dump(data, f, indent=2)
    print(f"[RAG] Checkpoints exported to {out_path}")


if __name__ == "__main__":
    rag = build_rag("/mnt/user-data/uploads/conversations.csv")
    print(f"\nTopic segments: {len(rag.topic_segments)}")
    print(f"Message checkpoints: {len(rag.msg_checkpoints)}")
    print("\nFirst 3 topics:")
    for i, seg in enumerate(rag.topic_segments[:3]):
        print(f"  {rag.topic_labels[i]}")
        print(f"  Summary: {seg.summary[:120]}...")

    print("\nTest retrieval:")
    ans = generate_answer(rag, "What do people talk about regarding food?")
    print(ans[:500])
