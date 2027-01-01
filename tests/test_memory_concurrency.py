"""Multi-process writers sharing one ToolAtlas memory database."""

from __future__ import annotations

import multiprocessing
from pathlib import Path

import pytest
from mcp import Client

from toolatlas.freeze_memory import check_no_sidecars, freeze_memory, verify_frozen_unchanged
from toolatlas.memory import ToolMemory
from toolatlas.memory_server import create_memory_server
from toolatlas.models import ExecutionStep, Rollout, ToolSpec
from toolatlas.storage import SQLiteStore


ALPHA = ToolSpec("alpha", "do alpha")


def _rollout(task_id: str, summary: str) -> Rollout:
    return Rollout(task_id, summary, [ExecutionStep("alpha", "use alpha")], True)


def _seed(path: Path, task_id: str = "q1", summary: str = "Normalize text") -> ToolMemory:
    memory = ToolMemory(path)
    memory.register_tools([ALPHA])
    memory.induce(task_id, summary, [_rollout(task_id, summary)])
    return memory


def _process_induce(path: str, task_id: str) -> None:
    memory = ToolMemory(path)
    memory.register_tools([ALPHA])
    memory.induce(task_id, f"Do {task_id} with alpha", [_rollout(task_id, f"Do {task_id} with alpha")])


def _process_quarantine(path: str, task_id: str) -> None:
    memory = ToolMemory(path)
    memory.set_trace_status(task_id, "quarantined", "manual security review")


def test_interleaved_instances_keep_both_traces(tmp_path):
    path = tmp_path / "memory.db"
    first = ToolMemory(path)
    second = ToolMemory(path)
    first.register_tools([ALPHA])
    second.register_tools([ALPHA])
    first.induce("t1", "Do alpha one", [_rollout("t1", "Do alpha one")])
    second.induce("t2", "Do alpha two", [_rollout("t2", "Do alpha two")])

    loaded = ToolMemory(path)
    assert set(loaded.traces) == {"t1", "t2"}
    assert loaded.stats()["executions"] == 2
    assert first.guide("Do alpha one")["playbook"]
    assert second.guide("Do alpha two")["playbook"]


def test_quarantine_is_visible_to_other_instances(tmp_path):
    path = tmp_path / "memory.db"
    writer = _seed(path)
    reader = ToolMemory(path)
    assert reader.guide("Normalize text")["playbook"]

    writer.set_trace_status("q1", "quarantined", "manual security review")

    assert reader.guide("Normalize text")["playbook"] == []
    assert reader.traces["q1"].status == "quarantined"
    assert "q1" in reader.refresh_status()["stale_or_blocked_traces"]
    due = {item["qid"] for item in reader.reverification_due()["traces_due"]}
    assert "q1" in due


def test_later_writer_does_not_revive_quarantined_trace(tmp_path):
    path = tmp_path / "memory.db"
    first = _seed(path, "q1", "Normalize text")
    second = ToolMemory(path)
    first.set_trace_status("q1", "quarantined", "manual security review")
    second.induce("q2", "Do alpha two", [_rollout("q2", "Do alpha two")])

    loaded = ToolMemory(path)
    assert loaded.traces["q1"].status == "quarantined"
    assert "q2" in loaded.traces
    assert loaded.guide("Normalize text")["playbook"] == []
    assert loaded.guide("Do alpha two")["playbook"]


def test_multiprocess_writers_do_not_lose_updates(tmp_path):
    path = tmp_path / "memory.db"
    ToolMemory(path).register_tools([ALPHA])
    context = multiprocessing.get_context("spawn")
    workers = [
        context.Process(target=_process_induce, args=(str(path), f"t{index}"))
        for index in range(4)
    ]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join(timeout=30)
        assert worker.exitcode == 0

    loaded = ToolMemory(path)
    assert set(loaded.traces) == {"t0", "t1", "t2", "t3"}
    assert loaded.stats()["traces"] == 4
    assert loaded.stats()["executions"] == 4


def test_multiprocess_quarantine_stops_serving(tmp_path):
    path = tmp_path / "memory.db"
    reader = _seed(path)
    assert reader.guide("Normalize text")["playbook"]

    context = multiprocessing.get_context("spawn")
    worker = context.Process(target=_process_quarantine, args=(str(path), "q1"))
    worker.start()
    worker.join(timeout=30)
    assert worker.exitcode == 0

    assert reader.guide("Normalize text")["playbook"] == []
    assert reader.stats()["stale_traces"] == 1


@pytest.mark.asyncio
async def test_shared_mcp_servers_see_writes_and_quarantine(tmp_path):
    path = tmp_path / "memory.db"
    writer = create_memory_server(path)
    reader = create_memory_server(path)
    async with Client(writer) as left, Client(reader) as right:
        await left.call_tool("register_tools", {"tools": [
            {"name": "alpha", "description": "do alpha", "input_schema": {"type": "object"}},
        ]})
        await left.call_tool("remember_execution", {
            "task_id": "q1", "summary": "Normalize text",
            "steps": [{"tool": "alpha", "rationale": "use alpha"}],
            "resolved": True,
        })
        guidance = await right.call_tool("get_guidance", {"task": "Normalize text"})
        assert guidance.structured_content["playbook"]

        await right.call_tool("remember_execution", {
            "task_id": "q2", "summary": "Do alpha two",
            "steps": [{"tool": "alpha", "rationale": "use alpha"}],
            "resolved": True,
        })
        stats = await left.call_tool("memory_stats", {})
        assert stats.structured_content["traces"] == 2

        await left.call_tool("set_trace_status", {
            "task_id": "q1", "status": "quarantined", "reason": "manual security review",
        })
        blocked = await right.call_tool("get_guidance", {"task": "Normalize text"})
        assert blocked.structured_content["playbook"] == []
        remaining = await right.call_tool("get_guidance", {"task": "Do alpha two"})
        assert remaining.structured_content["playbook"]


def test_frozen_read_only_mode_still_rejects_writes_and_stays_stable(tmp_path):
    source = tmp_path / "training.db"
    frozen = tmp_path / "frozen.db"
    _seed(source)
    record = freeze_memory(source, frozen)
    assert check_no_sidecars(frozen) == []

    memory = ToolMemory(frozen, read_only=True)
    assert memory.guide("Normalize text")["playbook"]
    with pytest.raises(RuntimeError, match="read-only"):
        memory.induce("q2", "Do alpha two", [_rollout("q2", "Do alpha two")])
    with pytest.raises(RuntimeError, match="read-only"):
        memory.set_trace_status("q1", "quarantined", "manual security review")
    with pytest.raises(RuntimeError, match="read-only"):
        memory.save()

    store = SQLiteStore(frozen, read_only=True)
    with pytest.raises(RuntimeError, match="read-only"):
        store.save({"tools": {}, "traces": {}, "strategies": {}, "executions": {}})
    with pytest.raises(RuntimeError, match="read-only"):
        with store.write_transaction():
            pass

    unchanged = verify_frozen_unchanged(frozen, record["frozen_sha256"])
    assert unchanged["integrity_check"] == "ok"
    assert check_no_sidecars(frozen) == []


def test_generation_advances_on_each_snapshot_save(tmp_path):
    path = tmp_path / "memory.db"
    memory = ToolMemory(path)
    store = SQLiteStore(path)
    start = store.generation()
    memory.register_tools([ALPHA])
    after_register = store.generation()
    memory.induce("q1", "Normalize text", [_rollout("q1", "Normalize text")])
    after_induce = store.generation()
    assert after_register > start
    assert after_induce > after_register
