"""Local single-user UI. The API token stays in this server process, never in the browser."""

from functools import cache
from typing import Any

import gradio as gr
import requests
from pydantic import SecretStr
from pydantic_settings import BaseSettings

Message = dict[str, str]
REQUEST_TIMEOUT = (5, 120)  # connect, read: an answer can take a while


class FrontendSettings(BaseSettings):
    api_base_url: str = "http://127.0.0.1:8000"
    api_token: SecretStr = SecretStr("")
    frontend_host: str = "127.0.0.1"
    frontend_port: int = 7860


@cache
def get_settings() -> FrontendSettings:
    return FrontendSettings()


def api_request(method: str, path: str, **kwargs: Any) -> requests.Response:
    settings = get_settings()
    response = requests.request(
        method,
        f"{settings.api_base_url.rstrip('/')}{path}",
        headers={"Authorization": f"Bearer {settings.api_token.get_secret_value()}"},
        timeout=REQUEST_TIMEOUT,
        **kwargs,
    )
    response.raise_for_status()
    return response


def load_chat_history() -> list[Message]:
    try:
        history = api_request("GET", "/history", params={"limit": 50}).json()
        messages: list[Message] = []
        for item in history:
            messages.append({"role": "user", "content": item["user_message"]})
            messages.append({"role": "assistant", "content": item["bot_response"]})
    except (requests.RequestException, ValueError, KeyError, TypeError):
        raise gr.Error("Could not load the history. Check that the backend is ready.") from None
    return messages


def send_message(message: str) -> tuple[str, list[Message]]:
    if not message.strip():
        raise gr.Error("Enter a question.")
    try:
        api_request("POST", "/chat", json={"text": message})
    except requests.RequestException:
        raise gr.Error("Could not get an answer. Please try again.") from None
    return "", load_chat_history()


def clear_chat() -> list[Message]:
    try:
        api_request("DELETE", "/history")
    except requests.RequestException:
        raise gr.Error("Could not clear the history.") from None
    return []


def create_chat_interface() -> gr.Blocks:
    interface: gr.Blocks
    with gr.Blocks(title="Document chat") as interface:
        gr.Markdown("# Document chat\nAsk questions about the HIPAA PDF. Local single-user demo.")
        chat = gr.Chatbot(label="Conversation", height=450)
        question = gr.Textbox(label="Question", max_length=4000)
        with gr.Row():
            send = gr.Button("Send", variant="primary")
            clear = gr.Button("Clear history")
        # One shared queue slot: the backend answers one question at a time.
        for trigger in (send.click, question.submit):
            trigger(
                send_message, question, [question, chat], concurrency_limit=1, concurrency_id="chat"
            )
        clear.click(clear_chat, outputs=chat, concurrency_limit=1, concurrency_id="chat")
        interface.load(load_chat_history, outputs=chat)
    return interface


def main() -> None:
    settings = get_settings()
    create_chat_interface().queue(max_size=16).launch(
        server_name=settings.frontend_host,
        server_port=settings.frontend_port,
        share=False,
        show_error=False,
        theme=gr.themes.Soft(),
    )


if __name__ == "__main__":
    main()
