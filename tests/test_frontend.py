import frontend.gradio_app as ui


def test_request_has_token_and_timeout(monkeypatch):
    class Response:
        def raise_for_status(self):
            pass

    captured = {}

    def request(method, url, **kwargs):
        captured.update(kwargs)
        return Response()

    monkeypatch.setattr(ui.requests, "request", request)
    monkeypatch.setattr(ui, "API_TOKEN", "server-secret")
    ui.api_request("GET", "/history")
    assert captured["headers"] == {"Authorization": "Bearer server-secret"}
    assert captured["timeout"] == (5, 120)


def test_history_is_rendered_as_question_answer_pairs(monkeypatch):
    class Response:
        def json(self):
            return [{"user_message": "question", "bot_response": "answer"}]

    monkeypatch.setattr(ui, "api_request", lambda *args, **kwargs: Response())
    assert ui.load_chat_history() == [("question", "answer")]


def test_interface_builds():
    interface = ui.create_chat_interface()
    assert interface is not None
    interface.close()
