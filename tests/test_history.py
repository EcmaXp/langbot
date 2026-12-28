import pytest
from pydantic_ai.messages import ModelRequest, ModelResponse


async def test_reply_chain_becomes_history(bot, discord):
    question = discord.ask("first")
    answer = discord.message("one", author=discord.bot_user, reply_to=question)
    rest = discord.message("two", author=discord.bot_user, reply_to=answer)

    await bot.receive(discord.ask("second", reply_to=rest))

    *history, last = bot.requests[-1]
    assert [type(message) for message in history] == [ModelRequest, ModelResponse]
    assert history[0].parts[0].content == "first"
    assert history[1].parts[0].content == "one\ntwo"
    assert last.parts[-1].content == "second"


async def test_system_message_becomes_instructions(bot, discord):
    system = discord.ask("[SYSTEM] Talk like a pirate.")

    await bot.receive(discord.ask("hello", reply_to=system))

    instructions = bot.infos[-1].instructions
    assert instructions.startswith(bot.module.DISCORD_SYSTEM_PROMPT)
    assert instructions.endswith("Talk like a pirate.")
    assert bot.prompt == ["hello"]


async def test_system_message_alone_asks_no_model(bot, discord):
    await bot.receive(discord.ask("[system] Talk like a pirate."))

    assert bot.requests == []
    assert discord.answers == ["[SYSTEM] System message is set."]


async def test_long_history_is_refused(load_bot, discord):
    bot = load_bot(LANGBOT_POLICY__INPUT_TOKEN_LIMIT="1KB")
    first = discord.ask("x" * 600)

    await bot.receive(discord.ask("y" * 600, reply_to=first))

    assert bot.requests == []
    assert discord.answers[0].startswith(":x: **Token limit exceeded")


@pytest.mark.parametrize("history", [[], [{"role": "assistant", "content": "hi"}]])
def test_history_must_end_with_a_user_turn(bot, history):
    with pytest.raises(ValueError, match="history must"):
        bot.module._split_history(history)


async def test_reply_to_an_answer_continues_the_conversation(bot, discord):
    await bot.receive(discord.ask("first"))

    await bot.receive(discord.ask("second", reply_to=discord.sent[-1]))

    question, answer, last = bot.requests[-1]
    assert question.parts[0].content == "first"
    assert answer.parts[0].content == "ok"
    assert last.parts[-1].content == "second"
