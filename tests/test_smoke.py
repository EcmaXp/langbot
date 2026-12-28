import importlib
import json

import pytest
from pydantic_ai import BinaryContent


@pytest.fixture
def run_smoke(load_bot, capsys):
    def run(*answers: str, error: Exception | None = None, images: bool = True):
        models = ["openai-responses:gpt-test"] if images else []
        bot = load_bot(LANGBOT_POLICY__ALLOWED_IMAGE_MODELS=json.dumps(models))
        bot.answer = error or "ok"
        bot.next_answers = list(answers)
        smoke = importlib.import_module("langbot.smoke")
        with bot.fakes(), pytest.raises(SystemExit) as exit_info:
            smoke.main()
        prompts = [messages[-1].parts[-1].content for messages in bot.requests]
        return int(exit_info.value.code), json.loads(capsys.readouterr().out), prompts

    return run


def test_text_and_image_pass(run_smoke):
    code, result, prompts = run_smoke("Pong", "**Red.**")

    assert code == 0
    assert result["ok"] is True
    assert result["chat_model"] == "openai-responses:gpt-test"
    for part in (result["text"], result["image"]):
        assert part["ok"] is True
        assert part["model"].startswith("function:")
        assert part["input_tokens"] > 0
        assert part["output_tokens"] > 0
    assert isinstance(prompts[0], str)
    assert isinstance(prompts[1][1], BinaryContent)


@pytest.mark.parametrize("answer", ["Blue", "This chat is not configured for images."])
def test_wrong_image_answer_fails(run_smoke, answer):
    code, result, _ = run_smoke("pong", answer)

    assert code == 1
    assert result["text"]["ok"] is True
    assert result["image"]["ok"] is False


def test_provider_error_fails_and_is_named(run_smoke):
    code, result, _ = run_smoke(error=RuntimeError("no credits"))

    assert code == 1
    assert result["text"]["error"] == "RuntimeError: no credits"


def test_images_off_is_reported_and_not_asked(run_smoke):
    code, result, prompts = run_smoke("pong", images=False)

    assert code == 0
    assert result["images_allowed"] is False
    assert result["image"] == {"skipped": "images are off for this bot"}
    assert len(prompts) == 1
