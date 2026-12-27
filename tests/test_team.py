import pytest
from agent import build_agent, notes_path
from langchain_core.messages import AIMessage

from scripted_model import ScriptedModel, call


def run(lead_replies, specialist_replies):
    lead = ScriptedModel(replies=lead_replies)
    worker = ScriptedModel(replies=specialist_replies)
    return build_agent(worker, lead).invoke({"messages": [("user", "Help me apply")]})


def delegate(name):
    return call("task", {"subagent_type": name, "description": "Do your part"})


@pytest.mark.parametrize("name", ["resume-tailor", "company-researcher"])
def test_specialist_can_write_its_own_notes(name):
    write = call("write_file", {"file_path": notes_path(name), "content": "raw notes"})
    result = run([delegate(name), AIMessage("done")], [write, AIMessage("finished answer")])
    assert notes_path(name) in result["files"]


@pytest.mark.parametrize("path", [notes_path("company-researcher"), "/elsewhere.md"])
def test_specialist_cannot_write_anywhere_else(path):
    write = call("write_file", {"file_path": path, "content": "x"})
    result = run([delegate("resume-tailor"), AIMessage("done")], [write, AIMessage("answer")])
    assert path not in result.get("files", {})


def test_lead_cannot_read_the_raw_notes():
    name = "resume-tailor"
    write = call("write_file", {"file_path": notes_path(name), "content": "SECRET NOTES"})
    read = call("read_file", {"file_path": notes_path(name)}, "call-2")
    result = run([delegate(name), read, AIMessage("done")], [write, AIMessage("answer")])
    tool_replies = [m.text for m in result["messages"] if m.type == "tool"]
    assert not any("SECRET NOTES" in reply for reply in tool_replies)
    assert "denied" in tool_replies[-1].lower()


def test_lead_receives_the_finished_answer():
    result = run([delegate("resume-tailor"), AIMessage("done")], [AIMessage("tailored bullets")])
    assert any(m.type == "tool" and "tailored bullets" in m.text for m in result["messages"])
