"""
Demo UI. Run with:

    python app_gradio.py

or in a Colab cell:

    from app_gradio import build_demo
    build_demo().launch(share=True)

Shows the full loop: record/upload -> transcript -> classification ->
routed ticket -> spoken confirmation. Keep this screen on-camera for your
demo video; it's the whole pitch in one view.
"""

from __future__ import annotations

import gradio as gr

from asr.sahara import SaharaASR
from config import LANGUAGE_PAIRS
from pipeline import AirlineVoiceAgent

_agent: AirlineVoiceAgent | None = None


def _get_agent() -> AirlineVoiceAgent:
    # Lazy singleton: avoids hitting Sahara/OpenAI auth at import time
    # (useful when e.g. running `pytest` without API keys set).
    global _agent
    if _agent is None:
        _agent = AirlineVoiceAgent(asr_model=SaharaASR())
    return _agent


def handle_submission(audio_path: str, language_label: str):
    if audio_path is None:
        return "Please record or upload audio first.", "", "", None

    language_code = next(
        code for code, pair in LANGUAGE_PAIRS.items() if pair.name == language_label
    )

    try:
        result = _get_agent().handle(audio_path, language_code)
    except Exception as exc:  # noqa: BLE001 - surfaced directly to the demo UI
        return f"Error: {exc}", "", "", None

    ticket = result.ticket
    details = ", ".join(
        f"{name.replace('_', ' ')}: {value}"
        for name, value in ticket.entities.model_dump(exclude_none=True).items()
    )
    ticket_summary = (
        f"Reference: {ticket.reference}\n"
        f"Category: {ticket.category}  |  Sentiment: {ticket.sentiment}\n"
        f"Routed to: {ticket.department}\n"
        f"Alert: {'YES' if ticket.is_alert else 'no'}\n"
        f"Details: {details or 'none mentioned'}\n"
        f"Summary: {ticket.summary_en}"
    )

    audio_out = result.confirmation_audio_url
    confirmation_text = result.confirmation_text
    if audio_out is None and result.confirmation_text:
        confirmation_text += "\n\n(Audio confirmation unavailable — TTS failed.)"

    return (
        result.transcript.transcript,
        ticket_summary,
        confirmation_text,
        audio_out,
    )


def build_demo() -> gr.Blocks:
    with gr.Blocks(title="African Airways Voice Feedback Agent") as demo:
        gr.Markdown(
            "# Voice Feedback Agent\n"
            "Speak a complaint, delay/cancellation report, staff comment, "
            "or compliment -- in English mixed with Yoruba, Swahili, or "
            "Amharic. The agent transcribes, classifies, files a ticket to "
            "the right desk, and replies out loud."
        )
        with gr.Row():
            with gr.Column():
                audio_in = gr.Audio(sources=["microphone", "upload"], type="filepath")
                language = gr.Dropdown(
                    choices=[p.name for p in LANGUAGE_PAIRS.values()],
                    value=LANGUAGE_PAIRS["yo"].name,
                    label="Primary language mixed with English",
                )
                submit = gr.Button("Submit feedback", variant="primary")
            with gr.Column():
                transcript_out = gr.Textbox(label="Transcript (Sahara)")
                ticket_out = gr.Textbox(label="Routed ticket", lines=5)
                confirmation_text_out = gr.Textbox(label="Spoken confirmation (text)")
                confirmation_audio_out = gr.Audio(label="Spoken confirmation (audio)")

        submit.click(
            fn=handle_submission,
            inputs=[audio_in, language],
            outputs=[transcript_out, ticket_out, confirmation_text_out, confirmation_audio_out],
        )
    return demo


if __name__ == "__main__":
    build_demo().launch()
