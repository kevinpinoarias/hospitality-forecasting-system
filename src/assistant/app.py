"""
Gradio chat front-end for the forecasting assistant (Track B, step 4 -
stretch goal). Wraps the existing LangChain agent (agent_forecast.py) - no
new agent logic here, just a real UI on top of what's already built and
verified.

The agent itself is built once, at module load, and shared across every
visitor - but each browser session gets its own unique conversation
thread_id (the chat ID, generated once per page load), so multiple people
using the public deployment at once never see each other's conversation
history.

The page opens in Gradio's normal look; a small button switches an optional warm look on and off
(the colours, fonts, header and footer live in theme.py).
"""

from __future__ import annotations

import os
import uuid

import gradio as gr
import requests

from src.assistant.agent_forecast import answer, build_agent
from src.assistant.chat_records import checked_chat_id
from src.assistant.tools import API_BASE_URL
from src.assistant.query_forecast import MODEL_INTRO_MESSAGE
from src.assistant.theme import CONTACT_EMAIL, CSS, HEAD, HEADER_HTML, INTRO_HTML, PRIVACY_HTML, RESTORE_JS, TOGGLE_JS

agent = build_agent()

STANDARD_CHOICE = {"id": "standard", "label": "Standard model (live)", "legend": "The live model.", "status": "The deployed model.", "available": True}


def load_model_choices() -> list[dict]:
    """The model picker's menu from the API's /versions list (only the models it can serve); the standard model alone if the API cannot be reached."""
    try:
        response = requests.get(f"{API_BASE_URL}/versions", timeout=30)
        response.raise_for_status()
        choices = [c for c in response.json()["choices"] if c.get("available")]
        return choices or [STANDARD_CHOICE]
    except Exception:
        return [STANDARD_CHOICE]


MODEL_CHOICES = {c["id"]: c for c in load_model_choices()}


def choice_label(choice: dict) -> str:
    return choice["label"] if choice["id"] == "standard" else f"{choice['id']} (under test)"


def legend_markdown(choice_id: str) -> str:
    c = MODEL_CHOICES.get(choice_id, STANDARD_CHOICE)
    return f"**{choice_label(c)}:** {c['legend']} *{c['status']}*"


def new_chat_id() -> tuple[str, str]:
    """A visit's chat ID, and the line under the chat that shows it. Made together, so the two always match."""
    chat_id = str(uuid.uuid4())
    return chat_id, f"Your chat ID: `{chat_id}`. To have this chat's record deleted, send the ID to {CONTACT_EMAIL}."


def chat_fn(message: str, history: list, thread_id: str, model_version: str) -> str:
    return answer(agent, message, checked_chat_id(thread_id), model_version)


with gr.Blocks(title="Hospitality Forecasting Assistant") as demo:
    with gr.Row(elem_id="style-bar"):
        style_toggle = gr.Button("Switch page style", size="sm", scale=0, min_width=170, elem_id="style-toggle")
    gr.HTML(HEADER_HTML, elem_classes="warm-only")
    with gr.Column(elem_id="main"):
        gr.HTML(INTRO_HTML, elem_classes="warm-only")
        with gr.Column(elem_id="chat-card"):
            # The model chosen below the chat, kept per visitor; the chat reads it with every message.
            selected_model = gr.State("standard")
            # One random ID per visit: the key of the chat's memory and of its records, shown under the chat. The page
            # holds it and sends it with every message (a gr.State lives on the server: it gave the chat a different
            # ID from the one shown, and is lost when the server restarts).
            chat_id = gr.Textbox(visible="hidden", elem_id="chat-id-value")
            gr.ChatInterface(
                fn=chat_fn,
                additional_inputs=[chat_id, selected_model],
                # A real, static greeting (not LLM-generated) so every new conversation
                # opens with the trained model's actual evaluated accuracy - see
                # MODEL_INTRO_MESSAGE's own comment for why this is a fixed string
                # shared with the system prompt rather than something asked of the LLM.
                chatbot=gr.Chatbot(value=[{"role": "assistant", "content": MODEL_INTRO_MESSAGE}]),
                title="Hospitality Forecasting Assistant",
                description=(
                    "Ask about the sales forecast in plain language - e.g. \"what's the forecast for next Saturday?\", "
                    "\"is anything special about this weekend?\", \"what if it rains?\", or \"how accurate was last "
                    "week's forecast?\". Answers are grounded in a real, live forecasting API - never invented."
                    "\n\n**Privacy:** your questions and the answers are recorded to check and improve this assistant. Please "
                    "don't type personal data. Messages are also sent to Google's Gemini API to write the answers. The hosting "
                    "service (Google Cloud Run) keeps standard request logs, which can include IP addresses. See \"Data and "
                    "privacy\" in the project README."
                ),
                examples=[
                    ["What's the forecast for next Saturday?"],
                    ["What's the forecast for next week, and is anything special about those days?"],
                    ["What if it rains this weekend?"],
                    ["How accurate was our forecast for last month?"],
                ],
            )
            # The model picker, under the chat: the standard model by default; the forecast log's versions are labelled as under test.
            model_choice = gr.Dropdown(
                choices=[(choice_label(c), c["id"]) for c in MODEL_CHOICES.values()], value="standard",
                label="Which model answers", interactive=True, elem_id="model-choice",
            )
            model_legend = gr.Markdown(legend_markdown("standard"), elem_id="model-legend")
            model_choice.change(lambda choice: (choice, legend_markdown(choice)), inputs=model_choice, outputs=[selected_model, model_legend])
            chat_id_line = gr.Markdown(elem_id="chat-id")
    gr.HTML(PRIVACY_HTML, elem_classes="warm-only")
    # Both run in the browser: the button flips the look, the load event restores the visitor's last choice.
    style_toggle.click(fn=None, js=TOGGLE_JS)
    demo.load(fn=None, js=RESTORE_JS)
    demo.load(new_chat_id, outputs=[chat_id, chat_id_line], api_visibility="private")

if __name__ == "__main__":
    # 0.0.0.0 works fine for local use too (still reachable via localhost),
    # and is required in a container - Cloud Run injects the real PORT to
    # listen on via this env var, defaulting to 7860 for local runs.
    demo.launch(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", 7860)), css=CSS, head=HEAD)
