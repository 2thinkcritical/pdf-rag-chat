"""Local single-user UI. The API token stays in the server process."""

import os
from typing import Any

import gradio as gr
import requests
from dotenv import load_dotenv

load_dotenv()
API_BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000").rstrip("/")
API_TOKEN = os.getenv("API_TOKEN", "")


def api_request(method: str, path: str, **kwargs: Any) -> requests.Response:
    response = requests.request(
        method,
        f"{API_BASE_URL}{path}",
        headers={"Authorization": f"Bearer {API_TOKEN}"},
        timeout=(5, 120),
        **kwargs,
    )
    response.raise_for_status()
    return response


def load_chat_history() -> list[tuple[str, str]]:
    try:
        history = api_request("GET", "/history", params={"limit": 50}).json()
        return [(item["user_message"], item["bot_response"]) for item in history]
    except (requests.RequestException, ValueError, KeyError):
        raise gr.Error(
            "Не удалось загрузить историю. Проверьте готовность backend и API_TOKEN."
        ) from None


def send_message(message: str) -> tuple[str, list[tuple[str, str]]]:
    if not message.strip():
        raise gr.Error("Введите вопрос.")
    try:
        api_request("POST", "/chat", json={"text": message})
    except requests.RequestException:
        raise gr.Error(
            "Не удалось получить ответ. Попробуйте повторить запрос."
        ) from None
    return "", load_chat_history()


def clear_chat() -> list[tuple[str, str]]:
    try:
        api_request("DELETE", "/history")
    except requests.RequestException:
        raise gr.Error("Не удалось очистить историю.") from None
    return []


def create_chat_interface() -> gr.Blocks:
    with gr.Blocks(
        title="Raft — чат с документом", theme=gr.themes.Soft()
    ) as interface:
        gr.Markdown(
            "# Чат с документом\nВопросы по HIPAA PDF. Локальное демо для одного пользователя."
        )
        chat = gr.Chatbot(label="Диалог", height=450)
        question = gr.Textbox(label="Вопрос", max_length=4000)
        with gr.Row():
            send = gr.Button("Отправить", variant="primary")
            clear = gr.Button("Очистить историю")
        send.click(
            send_message,
            question,
            [question, chat],
            concurrency_limit=1,
            concurrency_id="chat",
        )
        question.submit(
            send_message,
            question,
            [question, chat],
            concurrency_limit=1,
            concurrency_id="chat",
        )
        clear.click(
            clear_chat, outputs=chat, concurrency_limit=1, concurrency_id="chat"
        )
        interface.load(load_chat_history, outputs=chat)
    return interface


if __name__ == "__main__":
    create_chat_interface().queue(max_size=16).launch(
        server_name=os.getenv("FRONTEND_HOST", "127.0.0.1"),
        server_port=7860,
        share=False,
        show_error=False,
    )
