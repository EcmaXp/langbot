from __future__ import annotations

import contextlib
import importlib
import itertools
import os
import sys
from io import BytesIO
from unittest.mock import AsyncMock, Mock, patch

import attrs
import hikari
import pytest
from hikari.impl.entity_factory import EntityFactoryImpl
from PIL import Image
from pydantic_ai import models
from pydantic_ai.messages import ModelResponse, TextPart
from pydantic_ai.models.function import FunctionModel

models.ALLOW_MODEL_REQUESTS = False

GUILD_ID = 9
CHANNEL_ID = 10


def build(cls, **values):
    fields = {f.name.lstrip("_"): None for f in attrs.fields(cls) if f.init}
    return cls(**fields | values)


def image_bytes(
    image_format: str = "PNG",
    colors: tuple[str, ...] = ("red",),
    *,
    size: tuple[int, int] = (64, 64),
    noise: bool = False,
) -> bytes:
    images = [Image.new("RGB", size, color) for color in colors]
    if noise:
        images[0] = Image.merge("RGB", [Image.effect_noise(size, 100)] * 3)
    first, *rest = images
    buffer = BytesIO()
    options = {"save_all": True, "append_images": rest} if rest else {}
    first.save(buffer, format=image_format, **options)
    return buffer.getvalue()


class FakeDiscord:
    """The Discord side: real hikari objects over a fake REST client."""

    def __init__(self):
        self.ids = itertools.count(1000)
        self.files: dict[str, bytes] = {}
        self.messages: dict[int, hikari.Message] = {}
        self.sent: list[hikari.Message] = []

        self.app = Mock()
        self.app.update_presence = AsyncMock()
        self.app.rest = AsyncMock(spec=hikari.api.RESTClient)
        self.app.rest.create_message.side_effect = self._create_message
        self.app.rest.fetch_message.side_effect = self._fetch_message
        self.app.rest.trigger_typing = Mock(side_effect=self._typing)
        self.app.rest.fetch_channel.return_value = build(
            hikari.GuildTextChannel,
            app=self.app,
            id=hikari.Snowflake(CHANNEL_ID),
            type=hikari.ChannelType.GUILD_TEXT,
            guild_id=hikari.Snowflake(GUILD_ID),
        )

        self.bot_user = self.user("bot", is_bot=True)
        self.human = self.user("human")
        self.app.get_me = Mock(return_value=self.bot_user)

    @contextlib.asynccontextmanager
    async def _typing(self, channel):
        yield

    async def _fetch_message(self, channel, message_id):
        return self.messages[message_id]

    async def _create_message(
        self, channel, content=hikari.UNDEFINED, *, reply=None, **options
    ):
        message = self.message(
            None if content is hikari.UNDEFINED else content,
            author=self.bot_user,
            reply_to=reply,
        )
        self.sent.append(message)
        return message

    @property
    def answers(self) -> list[str | None]:
        return [message.content for message in self.sent]

    @property
    def deleted(self) -> list[int]:
        return [call.args[1] for call in self.app.rest.delete_messages.await_args_list]

    def next_id(self) -> hikari.Snowflake:
        return hikari.Snowflake(next(self.ids))

    def user(self, name: str, *, is_bot: bool = False) -> hikari.User:
        return build(
            hikari.users.UserImpl,
            app=self.app,
            id=self.next_id(),
            username=name,
            discriminator="0",
            is_bot=is_bot,
            is_system=False,
        )

    def attachment(
        self,
        filename: str,
        data: bytes = b"",
        *,
        size: int | None = None,
        width: int | None = 64,
        height: int | None = 64,
    ) -> hikari.Attachment:
        url = f"https://example.invalid/{next(self.ids)}/{filename}"
        self.files[url] = data
        return build(
            hikari.Attachment,
            id=self.next_id(),
            url=url,
            proxy_url=url,
            filename=filename,
            size=len(data) if size is None else size,
            width=width,
            height=height,
        )

    def message(
        self,
        content: str | None,
        *,
        author: hikari.User | None = None,
        attachments: tuple[hikari.Attachment, ...] = (),
        reply_to: hikari.Message | None = None,
        mentions: tuple[hikari.User, ...] = (),
    ) -> hikari.Message:
        message = build(
            hikari.Message,
            app=self.app,
            id=self.next_id(),
            channel_id=hikari.Snowflake(CHANNEL_ID),
            author=author or self.human,
            content=content,
            attachments=list(attachments),
            user_mentions={user.id: user for user in mentions},
            referenced_message=reply_to,
        )
        self.messages[message.id] = message
        return message

    def ask(self, text: str = "", **options) -> hikari.Message:
        return self.message(
            f"{self.bot_user.mention} {text}", mentions=(self.bot_user,), **options
        )


class FakeBot:
    """The bot under test, with a recording model in place of the provider."""

    def __init__(self, chatgpt, discord: FakeDiscord):
        self.module = chatgpt
        self.discord = discord
        self.gpt = chatgpt.ChatGPT(discord.app, chatgpt.Settings())
        self.agent = chatgpt._get_agent(self.gpt.model_name)
        self.answer: str | Exception = "ok"
        self.next_answers: list[str] = []
        self.finish_reason = "stop"
        self.requests: list[list] = []
        self.infos: list = []

    def _respond(self, messages, info):
        self.requests.append(messages)
        self.infos.append(info)
        if isinstance(self.answer, Exception):
            raise self.answer
        answer = self.next_answers.pop(0) if self.next_answers else self.answer
        return ModelResponse(parts=[TextPart(answer)], finish_reason=self.finish_reason)

    @contextlib.contextmanager
    def fakes(self):
        async def read(attachment):
            return self.discord.files[attachment.url]

        with (
            self.agent.override(model=FunctionModel(self._respond)),
            patch.object(hikari.Attachment, "read", read),
        ):
            yield

    @property
    def prompt(self) -> list:
        content = self.requests[-1][-1].parts[-1].content
        return [content] if isinstance(content, str) else list(content)

    async def receive(self, message: hikari.Message) -> None:
        event = build(hikari.GuildMessageCreateEvent, message=message)
        with self.fakes():
            await self.gpt.on_message(event)

    async def receive_edit(
        self, message: hikari.Message, content: str, *, mentions_bot: bool = True
    ) -> None:
        def user_payload(user):
            return {
                "id": str(user.id),
                "username": user.username,
                "discriminator": "0",
                "avatar": None,
                "bot": user.is_bot,
            }

        bot_user = self.discord.bot_user
        payload = {
            "id": str(message.id),
            "channel_id": str(CHANNEL_ID),
            "guild_id": str(GUILD_ID),
            "content": content,
            "author": user_payload(message.author),
            "mentions": [user_payload(bot_user)] if mentions_bot else [],
        }
        event = build(
            hikari.GuildMessageUpdateEvent,
            message=EntityFactoryImpl(self.discord.app).deserialize_partial_message(
                payload
            ),
        )
        with self.fakes():
            await self.gpt.on_message_edit(event)

    async def receive_delete(self, message: hikari.Message) -> None:
        event = build(
            hikari.GuildMessageDeleteEvent,
            app=self.discord.app,
            channel_id=hikari.Snowflake(CHANNEL_ID),
            message_id=message.id,
        )
        await self.gpt.on_message_delete(event)


@pytest.fixture
def discord() -> FakeDiscord:
    return FakeDiscord()


@pytest.fixture
def load_bot(monkeypatch, discord):
    """Import langbot again with the given variables, as a new pod does."""

    def load(**env: str) -> FakeBot:
        for name in list(os.environ):
            if name.startswith("LANGBOT_"):
                monkeypatch.delenv(name)
        env = {
            "ANTHROPIC_API_KEY": "test",
            "GEMINI_API_KEY": "test",
            "OPENAI_API_KEY": "test",
            "LANGBOT_DISCORD_TOKEN": "test",
            "LANGBOT_CHAT_MODEL": "openai-responses:gpt-test",
        } | env
        for name, value in env.items():
            monkeypatch.setenv(name, value)
        for name in list(sys.modules):
            if name.partition(".")[0] == "langbot":
                monkeypatch.delitem(sys.modules, name)
        return FakeBot(importlib.import_module("langbot.chatgpt"), discord)

    return load


@pytest.fixture
def bot(load_bot) -> FakeBot:
    return load_bot()
