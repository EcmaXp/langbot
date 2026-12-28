import json
from pathlib import Path

import pytest
import yaml
from conftest import image_bytes
from pydantic_ai import CodeExecutionTool, ImageUrl, WebSearchTool

MANIFESTS = Path(__file__).parent.parent / "kubernetes"
POLICY_PREFIX = "LANGBOT_POLICY__"


def read_manifests(kind: str) -> dict[str, dict]:
    documents = [
        document
        for path in sorted(MANIFESTS.glob("*.yaml"))
        for document in yaml.safe_load_all(path.read_text())
    ]
    return {
        document["metadata"]["name"]: document
        for document in documents
        if document["kind"] == kind
    }


CONFIG_MAPS = read_manifests("ConfigMap")
DEPLOYMENTS = read_manifests("Deployment")


def pod_env(deployment: dict) -> dict[str, str]:
    (container,) = deployment["spec"]["template"]["spec"]["containers"]
    env = {}
    for source in container["envFrom"]:
        if "configMapRef" in source:
            data = CONFIG_MAPS[source["configMapRef"]["name"]]["data"]
            env |= {source.get("prefix", "") + key: data[key] for key in data}
    return env | {item["name"]: item["value"] for item in container["env"]}


@pytest.fixture(params=DEPLOYMENTS.values(), ids=DEPLOYMENTS.keys())
def env(request) -> dict[str, str]:
    return pod_env(request.param)


@pytest.fixture
def bot(load_bot, env):
    return load_bot(**env)


def test_three_bots_are_shipped():
    assert len(DEPLOYMENTS) == 3


def test_policy_variables_exist(bot, env):
    names = {
        name.removeprefix(POLICY_PREFIX).lower()
        for name in env
        if name.startswith(POLICY_PREFIX)
    }
    assert names <= set(type(bot.module.policy).model_fields)


def test_provider_supports_the_tools(bot):
    assert {WebSearchTool, CodeExecutionTool} <= bot.agent.model.profile[
        "supported_native_tools"
    ]


async def test_text_gets_an_answer(bot, discord):
    await bot.receive(discord.ask("hello"))

    assert bot.prompt == ["hello"]
    assert discord.answers == ["ok"]


async def test_image_reaches_the_prompt_when_the_manifest_allows_it(bot, env, discord):
    photo = discord.attachment("photo.png", image_bytes())
    models = json.loads(env.get(f"{POLICY_PREFIX}ALLOWED_IMAGE_MODELS", "[]"))
    allowed = env["LANGBOT_CHAT_MODEL"] in models

    await bot.receive(discord.ask("what is this?", attachments=(photo,)))

    images = [part for part in bot.prompt if isinstance(part, ImageUrl)]
    assert len(images) == allowed
    assert ("Not read: `photo.png`" in discord.answers[0]) == (not allowed)


def test_image_model_list_names_the_model_of_the_bot(env):
    models = env.get(f"{POLICY_PREFIX}ALLOWED_IMAGE_MODELS")
    assert models is None or json.loads(models) == [env["LANGBOT_CHAT_MODEL"]]
