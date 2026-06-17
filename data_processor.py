"""
data_processor.py
Parses the conversations CSV into a flat, chronological list of messages.
Each conversation (row) is treated as a "day" of conversation.
Messages within each conversation are extracted in order.
"""

import pandas as pd
import re
from dataclasses import dataclass, field
from typing import List


@dataclass
class Message:
    global_index: int       # Chronological index across ALL messages
    conv_index: int         # Which conversation (row) this came from
    msg_index: int          # Position within that conversation
    speaker: str            # "User 1" or "User 2"
    text: str               # The actual message content


def parse_conversation(raw: str, conv_index: int, start_global: int) -> List[Message]:
    """Split a raw conversation string into individual Message objects."""
    messages = []
    # Split on newlines, each line is "User X: text"
    lines = [l.strip() for l in raw.strip().split('\n') if l.strip()]
    global_idx = start_global
    for msg_idx, line in enumerate(lines):
        # Match "User 1: ..." or "User 2: ..."
        match = re.match(r'^(User \d+):\s*(.+)$', line)
        if match:
            speaker = match.group(1)
            text = match.group(2).strip()
            messages.append(Message(
                global_index=global_idx,
                conv_index=conv_index,
                msg_index=msg_idx,
                speaker=speaker,
                text=text
            ))
            global_idx += 1
    return messages


def load_all_messages(csv_path: str) -> List[Message]:
    """Load entire CSV and return flat chronological list of messages."""
    df = pd.read_csv(csv_path, header=None)
    all_messages = []
    global_counter = 0

    for conv_idx, row in df.iterrows():
        raw = str(row[0])
        msgs = parse_conversation(raw, conv_idx, global_counter)
        all_messages.extend(msgs)
        global_counter += len(msgs)

    print(f"[DataProcessor] Loaded {len(df)} conversations → {len(all_messages)} total messages")
    return all_messages


if __name__ == "__main__":
    msgs = load_all_messages("/mnt/user-data/uploads/conversations.csv")
    print(f"Total messages: {len(msgs)}")
    print("First 5:")
    for m in msgs[:5]:
        print(f"  [{m.global_index}] {m.speaker}: {m.text[:60]}")
