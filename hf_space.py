"""
hf_space.py
Entry point specifically for Hugging Face Spaces deployment.
Handles the case where the CSV needs to be uploaded via the UI.
"""

import os
import gradio as gr
import json

# On HF Spaces, the CSV can be uploaded by the user or pre-bundled
# Set CSV_PATH env var in Space secrets to point to your CSV

CSV_PATH = os.environ.get("CSV_PATH", "./conversations.csv")
CACHE_DIR = os.environ.get("CACHE_DIR", "./rag_cache")

# Global state
rag = None
persona = None
system_ready = False
init_error = None


def initialize_system(csv_path: str):
    global rag, persona, system_ready, init_error
    try:
        from data_processor import load_all_messages
        from rag_system import build_rag
        from persona_extractor import build_persona

        print(f"[HF Space] Initializing from {csv_path}...")
        rag = build_rag(csv_path, CACHE_DIR)
        persona = build_persona(rag.messages)
        system_ready = True
        print("[HF Space] System ready!")
    except Exception as e:
        init_error = str(e)
        print(f"[HF Space] Init error: {e}")


def upload_and_init(file):
    """Handle CSV file upload and initialize system."""
    global CSV_PATH
    if file is None:
        return "❌ No file uploaded."
    CSV_PATH = file.name
    initialize_system(CSV_PATH)
    if system_ready:
        return f"✅ System initialized! {len(rag.messages):,} messages, {len(rag.topic_segments)} topics detected."
    return f"❌ Error: {init_error}"


def chat(message, history):
    if not system_ready:
        return "⚠️ System not initialized. Please upload your conversations.csv first."

    from app import respond
    return respond(message, history)


# Try auto-init if CSV exists
if os.path.exists(CSV_PATH):
    initialize_system(CSV_PATH)

# ─── Gradio UI ────────────────────────────────────────────────────────────────

with gr.Blocks(title="KaStack RAG Chatbot", theme=gr.themes.Soft(primary_hue="blue")) as demo:
    gr.Markdown("# 🤖 KaStack Labs — Conversation RAG Chatbot")

    if not system_ready:
        gr.Markdown("### Upload your conversations.csv to get started")
        with gr.Row():
            upload = gr.File(label="Upload conversations.csv", file_types=[".csv"])
            status = gr.Textbox(label="Status", interactive=False)
        upload.change(upload_and_init, inputs=upload, outputs=status)

    with gr.Row():
        with gr.Column(scale=3):
            chatbot_ui = gr.ChatInterface(
                fn=chat,
                examples=[
                    "What kind of person is this user?",
                    "What are their habits?",
                    "How do they talk?",
                    "What do people talk about regarding food?",
                    "Are there mentions of travel?",
                ],
                title="Ask anything about the conversations"
            )

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)
