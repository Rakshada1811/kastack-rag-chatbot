"""
persona_extractor.py
Extracts structured user persona from conversations.

Extracts:
  - Habits (sleep, food, exercise, daily routines)
  - Personal facts (relationships, job, location, pets, events)
  - Personality traits (humor, empathy, openness, positivity)
  - Communication style (message length, tone, emoji usage, questions asked)

Approach: Pattern matching + frequency counting over all messages.
All signals grounded in actual conversation text — no assumptions.
"""

import re
import json
from collections import Counter, defaultdict
from typing import List, Dict, Any
from dataclasses import dataclass, field, asdict

from data_processor import Message


# ─── Pattern Banks ────────────────────────────────────────────────────────────

HABIT_PATTERNS = {
    "late_sleeper": [
        r"\b(stay up late|night owl|can't sleep|insomnia|up at \d+am|up till|midnight)\b",
        r"\b(late night|can't wake up|sleep in|oversleep)\b"
    ],
    "early_riser": [
        r"\b(wake up early|morning person|sunrise|early bird|up at [456]am)\b"
    ],
    "coffee_drinker": [
        r"\b(coffee|espresso|latte|cappuccino|caffeine)\b"
    ],
    "tea_drinker": [
        r"\b(tea|green tea|herbal tea|chai)\b"
    ],
    "reader": [
        r"\b(love (to )?read|reading|book(s)?|novel|library|bookstore)\b"
    ],
    "gamer": [
        r"\b(video game|gaming|play(ing)? games|xbox|playstation|nintendo|steam)\b"
    ],
    "fitness_enthusiast": [
        r"\b(work ?out|gym|exercise|run|running|yoga|hiking|cycling|fitness|weights)\b"
    ],
    "cook": [
        r"\b(cook(ing)?|bake|baking|recipe|kitchen|meal prep|homemade)\b"
    ],
    "music_listener": [
        r"\b(listen to music|playlist|song|band|concert|album|spotify)\b"
    ],
    "traveler": [
        r"\b(travel|trip|vacation|visit|country|city|flew|flight|hotel)\b"
    ],
    "pet_owner": [
        r"\b(my (dog|cat|pet|bird|fish|rabbit)|have a (dog|cat))\b"
    ],
    "social_person": [
        r"\b(friends|hang out|party|going out|meet up|social)\b"
    ],
    "introvert": [
        r"\b(stay home|alone time|quiet|introvert|by myself|homebody)\b"
    ],
}

PERSONAL_FACT_PATTERNS = {
    "job": [
        r"\b(?:i[' ]?m|i am|work as|i work)\s+(?:a|an)?\s*([a-z]+(?:\s[a-z]+){0,2})\b",
    ],
    "student": [
        r"\b(student|studying|college|university|school|grad student|major in)\b"
    ],
    "relationship": [
        r"\b(boyfriend|girlfriend|husband|wife|partner|married|single|dating|divorced)\b"
    ],
    "has_children": [
        r"\b(my (kid|son|daughter|child|children|baby)|i have (a )?(kid|son|daughter))\b"
    ],
    "has_siblings": [
        r"\b(my (brother|sister|sibling)|older (brother|sister)|younger (brother|sister))\b"
    ],
    "location_mention": [
        r"\b(i live in|i[' ]?m from|moved to|based in|living in)\s+([A-Z][a-zA-Z ]+)\b"
    ],
    "health_topic": [
        r"\b(anxiety|depression|therapy|doctor|hospital|sick|chronic|medication|mental health)\b"
    ],
}

PERSONALITY_PATTERNS = {
    "humorous": [
        r"\b(lol|haha|lmao|joke|funny|hilarious|laugh|humor|witty)\b"
    ],
    "empathetic": [
        r"\b(i understand|i feel|must be hard|sorry to hear|that[' ]?s tough|i[' ]?m here)\b"
    ],
    "curious": [
        r"\b(wonder|interesting|tell me more|how does|why is|what do you think|curious)\b"
    ],
    "positive": [
        r"\b(love|amazing|awesome|great|wonderful|excited|happy|glad|fantastic|beautiful)\b"
    ],
    "anxious_or_stressed": [
        r"\b(worried|nervous|stressed|overwhelmed|anxious|scared|afraid|panic)\b"
    ],
    "nostalgic": [
        r"\b(used to|back in the day|remember when|miss|childhood|grew up)\b"
    ],
    "spiritual": [
        r"\b(god|faith|pray|church|spiritual|meditation|mindful|universe|believe)\b"
    ],
}

EMOJI_PATTERN = re.compile(
    "[\U0001F600-\U0001F64F\U0001F300-\U0001F5FF"
    "\U0001F680-\U0001F6FF\U0001F1E0-\U0001F1FF"
    "\U00002702-\U000027B0\U000024C2-\U0001F251]+",
    flags=re.UNICODE
)


# ─── Extraction Functions ──────────────────────────────────────────────────────

def extract_habits(messages: List[Message]) -> Dict[str, int]:
    """Count how many messages match each habit pattern."""
    habit_counts = Counter()
    full_text = " ".join(m.text.lower() for m in messages)

    for habit, patterns in HABIT_PATTERNS.items():
        for pat in patterns:
            matches = re.findall(pat, full_text, re.IGNORECASE)
            habit_counts[habit] += len(matches)

    # Return habits with at least 2 signal hits
    return {k: v for k, v in habit_counts.items() if v >= 2}


def extract_personal_facts(messages: List[Message]) -> Dict[str, Any]:
    """Extract personal facts from messages."""
    facts = defaultdict(list)
    full_text = " ".join(m.text for m in messages)

    for fact_type, patterns in PERSONAL_FACT_PATTERNS.items():
        for pat in patterns:
            matches = re.findall(pat, full_text, re.IGNORECASE)
            if matches:
                # Flatten tuples from group matches
                flat = []
                for m in matches:
                    if isinstance(m, tuple):
                        flat.extend([x for x in m if x])
                    else:
                        flat.append(m)
                facts[fact_type].extend(flat)

    # Deduplicate
    return {k: list(set(v))[:5] for k, v in facts.items() if v}


def extract_personality_traits(messages: List[Message]) -> Dict[str, int]:
    """Score personality traits from message patterns."""
    trait_counts = Counter()
    full_text = " ".join(m.text.lower() for m in messages)

    for trait, patterns in PERSONALITY_PATTERNS.items():
        for pat in patterns:
            matches = re.findall(pat, full_text, re.IGNORECASE)
            trait_counts[trait] += len(matches)

    # Normalize — return top traits with score >= 3
    return {k: v for k, v in sorted(trait_counts.items(), key=lambda x: -x[1]) if v >= 3}


def extract_communication_style(messages: List[Message]) -> Dict[str, Any]:
    """Analyze communication patterns."""
    if not messages:
        return {}

    lengths = [len(m.text.split()) for m in messages]
    avg_len = sum(lengths) / len(lengths)

    question_count = sum(1 for m in messages if "?" in m.text)
    exclamation_count = sum(1 for m in messages if "!" in m.text)
    emoji_count = sum(len(EMOJI_PATTERN.findall(m.text)) for m in messages)

    # Casual markers
    casual_words = re.findall(r'\b(lol|lmao|omg|tbh|idk|ngl|haha|bruh|bro|sis)\b',
                               " ".join(m.text.lower() for m in messages))

    # Tone classification
    if avg_len < 8:
        msg_length_style = "very short / concise"
    elif avg_len < 15:
        msg_length_style = "moderate length"
    else:
        msg_length_style = "long / detailed"

    tone = "casual" if len(casual_words) > 5 else "formal"
    if exclamation_count / max(len(messages), 1) > 0.3:
        tone = "enthusiastic / expressive"

    return {
        "avg_message_length_words": round(avg_len, 1),
        "message_length_style": msg_length_style,
        "questions_asked": question_count,
        "exclamations_used": exclamation_count,
        "emoji_usage": "frequent" if emoji_count > 20 else ("occasional" if emoji_count > 5 else "rare"),
        "casual_slang_count": len(casual_words),
        "overall_tone": tone
    }


def build_persona(messages: List[Message]) -> Dict[str, Any]:
    """
    Full persona extraction pipeline.
    Returns a structured JSON-serializable dict.
    """
    print(f"[Persona] Extracting persona from {len(messages)} messages...")

    habits = extract_habits(messages)
    facts = extract_personal_facts(messages)
    traits = extract_personality_traits(messages)
    comm_style = extract_communication_style(messages)

    # Top hobbies/interests from habits
    top_habits = sorted(habits, key=lambda h: habits[h], reverse=True)
    top_traits = sorted(traits, key=lambda t: traits[t], reverse=True)[:5]

    persona = {
        "habits": {
            "detected": top_habits,
            "signal_counts": habits
        },
        "personal_facts": facts,
        "personality_traits": {
            "top_traits": top_traits,
            "signal_counts": traits
        },
        "communication_style": comm_style,
        "summary": _generate_persona_summary(top_habits, top_traits, comm_style, facts)
    }

    print("[Persona] Extraction complete.")
    return persona


def _generate_persona_summary(habits, traits, style, facts) -> str:
    """Generate a one-paragraph natural language persona summary."""
    parts = []

    if traits:
        parts.append(f"This person comes across as {', '.join(traits[:3])}.")

    if habits:
        parts.append(f"They show strong signals of being a {' and '.join(habits[:3])}.")

    if style:
        parts.append(
            f"Their communication style is {style.get('overall_tone', 'neutral')} "
            f"with {style.get('message_length_style', 'moderate')} messages."
        )

    if facts.get("relationship"):
        rel = facts["relationship"][0] if facts["relationship"] else ""
        if rel:
            parts.append(f"They have mentioned being {rel}.")

    if facts.get("has_children"):
        parts.append("They appear to have children.")

    return " ".join(parts) if parts else "Not enough data to generate a summary."


if __name__ == "__main__":
    from data_processor import load_all_messages
    msgs = load_all_messages("/mnt/user-data/uploads/conversations.csv")
    persona = build_persona(msgs)
    print(json.dumps(persona, indent=2))
