import pytest

from langbot.utils import DISCORD_MESSAGE_LIMIT, _fence_states, split_message

CODE = "\n".join(f"    value_{i} = compute({i})" for i in range(300))

LONG_TEXTS = {
    "paragraphs": "\n\n".join(f"Paragraph {i}. " + "word " * 60 for i in range(20)),
    "one_line": "x" * 7000,
    "korean": "안녕하세요 반갑습니다. " * 500,
    "code": f"Before\n\n```python\n{CODE}\n```\n\nAfter",
    "tilde_code": f"~~~~python\n{CODE}\n```\n{CODE}\n~~~~",
    "headings": "\n".join(f"## Part {i}\n" + "text " * 150 for i in range(12)),
}


def is_fence(line: str) -> bool:
    return line.lstrip().startswith(("```", "~~~"))


def visible_text(text: str) -> str:
    kept = [line for line in text.split("\n") if not is_fence(line)]
    return "".join("".join(kept).split())


@pytest.fixture(params=LONG_TEXTS.values(), ids=LONG_TEXTS.keys())
def long_text(request) -> str:
    return request.param


def test_every_part_fits_into_a_discord_message(long_text):
    chunks = split_message(long_text)
    assert len(chunks) > 1
    assert max(map(len, chunks)) <= DISCORD_MESSAGE_LIMIT


def test_no_text_is_lost(long_text):
    chunks = split_message(long_text)
    assert "".join(map(visible_text, chunks)) == visible_text(long_text)


def test_every_part_closes_its_code_block(long_text):
    for chunk in split_message(long_text):
        assert _fence_states(chunk.split("\n"))[-1] is None


def test_code_block_reopens_with_its_language():
    chunks = split_message(LONG_TEXTS["code"])
    middle = chunks[1:-1]
    assert middle
    assert all(chunk.startswith("```python\n") for chunk in middle)


def test_short_text_stays_one_message():
    assert split_message("  hello  ") == ["hello"]
    assert split_message("x" * DISCORD_MESSAGE_LIMIT) == ["x" * DISCORD_MESSAGE_LIMIT]


def test_blank_text_gives_no_message():
    assert split_message(" \n ") == []
