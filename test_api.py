import os
from types import SimpleNamespace
from unittest.mock import patch
from streamlit.testing.v1 import AppTest

os.environ["APP_ACCESS_PASSWORD"] = "test-only-password-123"
os.environ["DEEPSEEK_API_KEY"] = "test-placeholder"
calls = []

def model_reply(url, **kwargs):
    assert url == "https://api.deepseek.com/chat/completions"
    calls.append(kwargs)
    content = "60" if kwargs["json"]["max_tokens"] == 12 else "测试结果：研报观点。"
    return SimpleNamespace(status_code=200, json=lambda: {"choices": [{"message": {"content": content}}]})

with patch("requests.post", side_effect=model_reply):
    app = AppTest.from_file("app.py")
    app.run()
    assert not app.exception, str(app.exception)
    assert len(app.chat_input) == 0
    assert not calls
    app.text_input[0].set_value("wrong").run()
    app.button[0].click().run()
    assert any("不正确" in e.value for e in app.error)
    assert not calls
    app.text_input[0].set_value(os.environ["APP_ACCESS_PASSWORD"]).run()
    app.button[0].click().run()
    assert not app.exception, str(app.exception)
    assert len(app.chat_input) == 1
    app.chat_input[0].set_value("测试金融研报").run()
    assert not app.exception, str(app.exception)
    assert len(calls) == 2, len(calls)
    assert calls[0]["headers"]["Authorization"] == "Bearer test-placeholder"
    assert calls[0]["json"]["model"] == "deepseek-flash"
    assert calls[0]["json"]["thinking"] == {"type": "disabled"}
    assert calls[0]["json"]["max_tokens"] == 1200
    assert calls[1]["json"]["max_tokens"] == 12
    assert not calls[0]["allow_redirects"]
    assert len(app.chat_message) == 2
    assert app.metric[0].value == "60%"
    logout = next(b for b in app.button if b.label == "退出登录")
    logout.click().run()
    assert not app.exception, str(app.exception)
    assert len(app.chat_input) == 0
    assert len(calls) == 2
print("PASS: password gate, wrong password rejection, model mock, sentiment, logout")
