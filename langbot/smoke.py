"""Ask the configured model one text and one image question, as the bot does."""

import asyncio
import json
import sys
import time
from io import BytesIO
from typing import Any

from PIL import Image
from pydantic_ai import BinaryContent

from .chatgpt import OUTPUT_TOKEN_LIMIT, Chat
from .options import policy, settings

TEXT_PROMPT = "Reply with the single word: pong"
IMAGE_PROMPT = "What single color fills this image? Reply with one English word."


def _red_image() -> BinaryContent:
    buffer = BytesIO()
    Image.new("RGB", (64, 64), "red").save(buffer, format="PNG")
    return BinaryContent(data=buffer.getvalue(), media_type="image/png")


async def _ask(content: Any, expected: str) -> dict[str, Any]:
    chat = Chat([{"role": "user", "content": content}], settings.chat_model, settings)
    started = time.monotonic()
    try:
        answer = await chat.ask(max_tokens=OUTPUT_TOKEN_LIMIT, user_id=0)
    except Exception as e:
        return {
            "ok": False,
            "seconds": round(time.monotonic() - started, 1),
            "error": f"{type(e).__name__}: {e}",
        }

    usage = chat.last_result.usage
    return {
        "ok": answer.strip(" .!*`\n").lower() == expected,
        "seconds": round(time.monotonic() - started, 1),
        "model": chat.last_result.all_messages()[-1].model_name,
        "input_tokens": usage.input_tokens,
        "output_tokens": usage.output_tokens,
        "answer": answer,
    }


async def smoke() -> dict[str, Any]:
    images_allowed = settings.chat_model in policy.allowed_image_models
    text = await _ask(TEXT_PROMPT, "pong")
    if images_allowed:
        image = await _ask([IMAGE_PROMPT, _red_image()], "red")
    else:
        image = {"skipped": "images are off for this bot"}

    return {
        "ok": text["ok"] and image.get("ok", True),
        "chat_model": settings.chat_model,
        "images_allowed": images_allowed,
        "text": text,
        "image": image,
    }


def main() -> None:
    result = asyncio.run(smoke())
    print(json.dumps(result, ensure_ascii=False, indent=2))
    sys.exit(not result["ok"])


if __name__ == "__main__":
    main()
