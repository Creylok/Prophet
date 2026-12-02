"""Fewer tools in each chat call (Prophet_v2#280): a core, the groups the talk needs, open_tools."""

import pytest
from fake_ollama import FakeOllama, call, say
from test_agent import wait_status

from prophet import toolsets
from prophet.tools import Tool


async def _run(args, ctx):
    return {}


def tool(name, **kw):
    return Tool(name, "", {"type": "object", "properties": {}}, _run, **kw)


def sample() -> dict[str, Tool]:
    names = ["current_time", "search_memory", "start_task", "remember", "compute"]
    tools = [tool(n) for n in names]
    tools += [tool(n) for n in toolsets.FILES]
    tools += [tool("draft_agent"), tool("list_llm_nodes"), tool("analyze")]
    tools += [tool(f"query_s{i}", source=f"s{i}", node="mac") for i in range(8)]
    tools += [
        tool(f"mac__web_web_{t}", node="mac", remote=f"web_web_{t}", server="web")
        for t in ("search", "read")
    ]
    tools += [
        tool(f"mac__mail_mail_{t}", node="mac", remote=f"mail_mail_{t}", server="mail")
        for t in ("search", "send", "save_attachments")
    ]
    return {t.name: t for t in tools}


def offered(text="", used=(), opened=()) -> set[str]:
    return set(toolsets.narrow(sample(), text.lower(), set(used), set(opened)))


def test_the_core_stays_and_groups_come_by_words_use_or_asking():
    assert len(sample()) > toolsets.NARROW_OVER
    plain = offered("hello, how are you?")
    assert {"current_time", "search_memory", "start_task", "remember", "compute"} <= plain
    assert not plain & {"read_file", "draft_agent", "query_s1", "mac__web_web_search"}
    assert "open_tools" in plain
    web = offered("найди в интернете новости про выборы")
    assert {"mac__web_web_search", "mac__web_web_read"} <= web
    assert "mac__mail_mail_send" not in web and "read_file" not in web
    assert "read_file" in offered("прочитай файл отчёта") and "query_s3" not in offered("hi")
    assert "query_s3" in offered("сколько звонков было в ноябре?")
    assert "draft_agent" in offered("make an agent that runs every Monday")
    assert "mac__mail_mail_search" in offered("что пришло на почту?")
    # A tool this chat used keeps its group; a group the model opened stays open.
    assert "write_file" in offered("go on", used={"read_file"})
    assert "query_s0" in offered("go on", opened={"data"})


def test_few_tools_are_all_offered():
    few = {n: t for n, t in list(sample().items())[:10]}
    assert toolsets.narrow(few, "", set(), set()) == few


@pytest.fixture
def narrow_early(monkeypatch):
    monkeypatch.setattr(toolsets, "NARROW_OVER", 10)


def test_the_chat_opens_a_group_and_gets_its_tools_on_the_next_step(make_client, narrow_early):
    fake = FakeOllama(replies=[call("open_tools", group="files"), say("Now I can read files.")])
    client = make_client(fake)
    run = client.post("/api/messages", json={"text": "hello"}).json()["run_id"]
    assert wait_status(client, run)["status"] == "done"
    first, second = ({t["function"]["name"] for t in c["tools"]} for c in fake.chats)
    assert "read_file" not in first and "open_tools" in first
    enum = next(t for t in fake.chats[0]["tools"] if t["function"]["name"] == "open_tools")
    assert "files" in enum["function"]["parameters"]["properties"]["group"]["enum"]
    assert "read_file" in second and "draft_agent" not in second


def test_a_server_names_its_own_words():
    lights = {
        t.name: t
        for t in (
            Tool(
                f"pc__rgb_rgb_{n}",
                "Acts: the case lighting.\nWords: свет, подсветк, корпус, light",
                {"type": "object", "properties": {}},
                _run,
                node="pc",
                remote=f"rgb_rgb_{n}",
                server="rgb",
            )
            for n in ("set", "off")
        )
    }
    tools = {**sample(), **lights}
    assert toolsets.described(lights["pc__rgb_rgb_set"].description) == [
        "свет",
        "подсветк",
        "корпус",
        "light",
    ]
    assert "pc__rgb_rgb_off" in toolsets.narrow(tools, "выключи подсветку", set(), set())
    assert "pc__rgb_rgb_off" not in toolsets.narrow(tools, "привет", set(), set())


def test_a_group_used_today_stays_open_after_answers_without_tools(make_client, narrow_early):
    fake = FakeOllama(
        replies=[call("list_files", node="nowhere", path="x"), say("Could not.")]
        + [say("Done.") for _ in range(4)]
    )
    client = make_client(fake)
    for text in ("hello", "go on", "and?", "more", "again"):
        run = client.post("/api/messages", json={"text": text}).json()["run_id"]
        assert wait_status(client, run)["status"] == "done"
    last = {t["function"]["name"] for t in fake.chats[-1]["tools"]}
    assert "read_file" in last
