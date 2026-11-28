import frontend.gradio_app as ui


def test_request_has_token_and_timeout(monkeypatch):
    class Response:
        def raise_for_status(self):
            pass

    captured = {}

    def request(method, url, **kwargs):
        captured.update(kwargs, url=url)
        return Response()

    monkeypatch.setattr(ui.requests, "request", request)
    monkeypatch.setattr(ui, "get_settings", lambda: ui.FrontendSettings(api_token="server-secret"))
    ui.api_request("GET", "/history")
    assert captured["headers"] == {"Authorization": "Bearer server-secret"}
    assert captured["timeout"] == (5, 120)
    assert captured["url"] == "http://127.0.0.1:8000/history"


def test_history_is_rendered_as_chat_messages(monkeypatch):
    class Response:
        def json(self):
            return [{"user_message": "question", "bot_response": "answer"}]

    monkeypatch.setattr(ui, "api_request", lambda *args, **kwargs: Response())
    assert ui.load_chat_history() == [
        {"role": "user", "content": "question"},
        {"role": "assistant", "content": "answer"},
    ]


def test_interface_builds():
    interface = ui.create_chat_interface()
    assert interface is not None
    interface.close()
