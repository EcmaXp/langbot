import pytest
from conftest import image_bytes
from pydantic_ai import ImageUrl

IMAGES_ON = {"LANGBOT_POLICY__ALLOWED_IMAGE_MODELS": '["openai-responses:gpt-test"]'}


@pytest.fixture
def image_bot(load_bot):
    return load_bot(**IMAGES_ON)


async def test_text_file_joins_the_prompt(bot, discord):
    note = discord.attachment("note.txt", "안녕".encode())

    await bot.receive(discord.ask("read this", attachments=(note,)))

    assert bot.prompt == ["read this\n\n안녕"]


async def test_two_text_files_keep_their_names(bot, discord):
    files = (discord.attachment("a.py", b"A"), discord.attachment("b.md", b"B"))

    await bot.receive(discord.ask("compare", attachments=files))

    assert bot.prompt == ["compare\n\na.py:\nA\n\nb.md:\nB"]


async def test_large_text_file_is_refused(bot, discord):
    large = discord.attachment("a.log", b"x" * 4096)

    await bot.receive(discord.ask("read this", attachments=(large,)))

    assert bot.requests == []
    assert "It must be at most 3 KB" in discord.answers[0]


async def test_too_many_files_are_refused(bot, discord):
    files = tuple(discord.attachment(f"{i}.txt", b"x") for i in range(4))

    await bot.receive(discord.ask("read these", attachments=files))

    assert bot.requests == []
    assert discord.answers[0].startswith(":x: **Too many attachments (4 > 3)**")


async def test_image_reaches_the_prompt_as_a_link(image_bot, discord):
    photo = discord.attachment("photo.png", image_bytes())

    await image_bot.receive(discord.ask("what is this?", attachments=(photo,)))

    text, image = image_bot.prompt
    assert text == "what is this?"
    assert isinstance(image, ImageUrl)
    assert image.url == photo.url
    assert image.vendor_metadata == {"detail": "auto"}


async def test_image_from_the_replied_message_reaches_the_history(image_bot, discord):
    photo = discord.attachment("photo.png", image_bytes())
    post = discord.message("look", attachments=(photo,))

    await image_bot.receive(discord.ask("what is this?", reply_to=post))

    _, image = image_bot.requests[-1][0].parts[0].content
    assert image.url == photo.url


async def test_skipped_files_are_named_below_the_answer(image_bot, discord):
    files = (
        discord.attachment("photo.heic", b"heic"),
        discord.attachment("report.pdf", b"pdf"),
    )

    await image_bot.receive(discord.ask("what is this?", attachments=files))

    assert image_bot.prompt == ["what is this?"]
    assert discord.answers == ["ok\n\n-# Not read: `photo.heic`, `report.pdf`"]


async def test_image_is_named_when_images_are_off(bot, discord):
    photo = discord.attachment("photo.png", image_bytes())
    post = discord.message("look", attachments=(photo,))

    await bot.receive(discord.ask("what is this?", reply_to=post))

    assert discord.answers == ["ok\n\n-# Not read: `photo.png`"]


async def test_skipped_file_is_named_once_per_conversation(bot, discord):
    photo = discord.attachment("photo.png", image_bytes())
    await bot.receive(discord.ask("what is this?", attachments=(photo,)))

    await bot.receive(discord.ask("and now?", reply_to=discord.sent[-1]))

    assert discord.answers[-1] == "ok"


async def test_skipped_file_is_named_when_the_model_fails(bot, discord):
    bot.answer = RuntimeError("overloaded")
    photo = discord.attachment("photo.png", image_bytes())

    await bot.receive(discord.ask("what is this?", attachments=(photo,)))

    assert discord.answers == [
        ":warning: **RuntimeError** - overloaded\n\n-# Not read: `photo.png`"
    ]


async def test_files_of_a_system_message_are_named(image_bot, discord):
    files = (
        discord.attachment("style.png", image_bytes()),
        discord.attachment("rules.pdf", b"pdf"),
    )

    await image_bot.receive(discord.ask("[SYSTEM] Use this style", attachments=files))

    assert discord.answers == [
        "[SYSTEM] System message is set.\n\n-# Not read: `rules.pdf`, `style.png`"
    ]


async def test_skipped_file_is_named_next_to_an_answer_file(bot, discord):
    bot.answer = "word " * 5000
    photo = discord.attachment("photo.png", image_bytes())

    await bot.receive(discord.ask("write a book", attachments=(photo,)))

    assert discord.answers == ["-# Not read: `photo.png`"]


async def test_file_of_a_system_message_is_named_once(bot, discord):
    rules = discord.attachment("rules.pdf", b"pdf")
    await bot.receive(discord.ask("[SYSTEM] Use this style", attachments=(rules,)))

    await bot.receive(discord.ask("hello", reply_to=discord.sent[-1]))

    assert discord.answers == [
        "[SYSTEM] System message is set.\n\n-# Not read: `rules.pdf`",
        "ok",
    ]
