from unittest.mock import AsyncMock, Mock

import hikari
import pytest
from hikari.impl.rest import RESTClientImpl


async def test_answer_replies_to_the_question(bot, discord):
    question = discord.ask("hello")

    await bot.receive(question)

    assert discord.answers == ["ok"]
    options = discord.app.rest.create_message.await_args.kwargs
    assert options["reply"] is question
    assert options["mentions_reply"] is True
    assert options["flags"] == hikari.MessageFlag.SUPPRESS_EMBEDS


async def test_long_answer_becomes_a_chain_with_one_mention(bot, discord):
    question = discord.ask("tell me a lot")
    bot.answer = "\n\n".join(f"{i} " + "word " * 100 for i in range(10))

    await bot.receive(question)

    calls = discord.app.rest.create_message.await_args_list
    assert len(calls) == 4
    assert [call.kwargs["reply"] for call in calls] == [question, *discord.sent[:-1]]
    assert [call.kwargs["mentions_reply"] for call in calls] == [
        True,
        False,
        False,
        False,
    ]


async def test_very_long_answer_becomes_a_file(bot, discord):
    bot.answer = "word " * 5000

    await bot.receive(discord.ask("write a book"))

    (call,) = discord.app.rest.create_message.await_args_list
    assert call.kwargs["attachment"].filename == "message.md"


async def test_usage_adds_up(bot, discord):
    await bot.receive(discord.ask("hello"))
    once = bot.gpt.state["total_tokens"]
    await bot.receive(discord.ask("hello"))

    assert once > 0
    assert bot.gpt.state["total_tokens"] == 2 * once


@pytest.mark.parametrize("from_bot", [True, False], ids=["bot", "no_mention"])
async def test_other_messages_get_no_answer(bot, discord, from_bot):
    message = (
        discord.ask("hello", author=discord.user("other", is_bot=True))
        if from_bot
        else discord.message("hello")
    )

    await bot.receive(message)

    assert bot.requests == []
    assert discord.sent == []


async def test_provider_error_is_visible(bot, discord):
    bot.answer = RuntimeError("no credits")

    await bot.receive(discord.ask("hello"))

    assert discord.answers == [":warning: **RuntimeError** - no credits"]


async def test_delete_removes_every_part_of_the_answer(bot, discord):
    question = discord.ask("tell me a lot")
    bot.answer = "word " * 1000
    await bot.receive(question)
    parts = {message.id for message in discord.sent}

    await bot.receive_delete(question)

    assert len(parts) == 3
    assert set(discord.deleted) == parts


async def test_edit_replaces_the_answer(bot, discord):
    question = discord.ask("one")
    await bot.receive(question)
    bot.answer = "new"

    await bot.receive_edit(question, f"{discord.bot_user.mention} two")

    assert discord.deleted == [discord.sent[0].id]
    assert discord.answers == ["ok", "new"]
    assert bot.prompt == ["two"]


def http_error(cls: type[hikari.HTTPResponseError], code: int) -> Exception:
    return cls(url="", headers={}, raw_body=b"", message="", code=code)


@pytest.fixture
def delete_message(discord) -> AsyncMock:
    """Put the real hikari method between the bot and one failing request."""
    client = Mock(delete_message=AsyncMock())

    async def delete_messages(channel, message):
        await RESTClientImpl.delete_messages(client, channel, message)

    discord.app.rest.delete_messages.side_effect = delete_messages
    return client.delete_message


DELETE_FAILURES = {
    "gone": http_error(hikari.NotFoundError, 10008),
    "forbidden": http_error(hikari.ForbiddenError, 50001),
    "network": OSError("connection lost"),
}


@pytest.mark.parametrize(
    "failure", DELETE_FAILURES.values(), ids=DELETE_FAILURES.keys()
)
async def test_clean_up_goes_on_after_a_failed_delete(
    bot, discord, delete_message, failure
):
    question = discord.ask("tell me a lot")
    bot.answer = "word " * 1000
    await bot.receive(question)
    parts = {message.id for message in discord.sent}
    delete_message.side_effect = [failure, None, None]
    bot.answer = "new"

    await bot.receive_edit(question, f"{discord.bot_user.mention} two")

    assert set(discord.deleted) == parts
    assert discord.answers[-1] == "new"


async def test_edit_without_a_mention_only_removes_the_answer(bot, discord):
    question = discord.ask("one")
    await bot.receive(question)

    await bot.receive_edit(question, "never mind", mentions_bot=False)

    assert discord.deleted == [discord.sent[0].id]
    assert len(bot.requests) == 1
