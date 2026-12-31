"""Unit tests for ShiluMemoryProvider."""

from __future__ import annotations

import hashlib
import json
import stat
import subprocess
from pathlib import Path

import pytest

from memory_bench.memory import REGISTRY, get_memory_provider
from memory_bench.memory.shilu import ShiluMemoryProvider, _parse_epoch_us, _unit_dir_name
from memory_bench.models import Document


def _make_fake_binary(tmp_path: Path) -> Path:
    script = tmp_path / "fake-shilu"
    script.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    script.chmod(script.stat().st_mode | stat.S_IXUSR)
    return script


def test_registry_and_metadata() -> None:
    assert "shilu" in REGISTRY
    provider = get_memory_provider("shilu")
    assert isinstance(provider, ShiluMemoryProvider)
    assert provider.name == "shilu"
    assert provider.kind == "local"
    assert provider.link == "https://github.com/shilu-rs/shilu"


def test_helpers() -> None:
    assert _unit_dir_name("User_A") != _unit_dir_name("user-a")
    assert _parse_epoch_us("2026-01-10T09:00:00Z") == 1768035600_000_000
    assert _parse_epoch_us(None) == 0


def test_ingest_and_retrieve_per_user_isolation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_bin = _make_fake_binary(tmp_path)
    provider = ShiluMemoryProvider(binary=str(fake_bin))
    provider.prepare(tmp_path / "store", reset=True)

    stores: dict[str, list[dict]] = {}

    def fake_run(cmd, *, input=None, **_kw):
        db_path = Path(cmd[cmd.index("--db") + 1])
        trust_path = Path(cmd[cmd.index("--trust") + 1])
        unit_key = str(db_path.parent)
        subcmd = cmd[cmd.index("--allow") + 2]

        if subcmd == "init":
            db_path.write_text("", encoding="utf-8")
            trust_path.mkdir(parents=True, exist_ok=True)
            stores[unit_key] = []
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

        if subcmd == "import":
            items = stores[unit_key]
            for line in (input or "").splitlines():
                if not line.strip():
                    continue
                rec = json.loads(line)
                raw = rec["text"].encode("utf-8")
                items.append(
                    {
                        "w": len(items) + 1,
                        "source": rec["source"],
                        "text": rec["text"],
                        "sha": hashlib.sha256(raw).hexdigest(),
                    }
                )
            return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps({"inserted": len(items)}), stderr="")

        if subcmd == "locate":
            req = json.loads(input or "{}")
            terms = [t.lower() for t in req["query"].split() if t]
            hits = [
                {"w": i["w"], "source": i["source"], "quote_sha256": i["sha"]}
                for i in stores[unit_key]
                if any(t in i["text"].lower() for t in terms)
            ]
            payload = {"cursor": "root-1", "searchable_s": len(stores[unit_key]), "revocation_epoch": 0, "evidence": hits[: req["limit"]]}
            return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(payload), stderr="")

        if subcmd == "open":
            req = json.loads(input or "{}")
            item = next(i for i in stores[unit_key] if i["w"] == req["witness"])
            raw = item["text"].encode("utf-8")
            chunk = raw[req["offset"] : req["offset"] + req["length"]]
            payload = {
                "cursor": req["cursor"],
                "evidence": [
                    {
                        "w": item["w"],
                        "derived": False,
                        "offset": req["offset"],
                        "length": len(chunk),
                        "total_bytes": len(raw),
                        "range_sha256": hashlib.sha256(chunk).hexdigest(),
                        "quote_sha256": item["sha"],
                        "text": chunk.decode("utf-8"),
                    }
                ],
            }
            return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(payload), stderr="")

        raise AssertionError(f"Unexpected subcommand: {subcmd}")

    monkeypatch.setattr(subprocess, "run", fake_run)

    provider.ingest(
        [
            Document(
                id="doc-alice",
                content="",
                user_id="alice",
                timestamp="2026-01-10T09:00:00Z",
                messages=[{"role": "user", "content": "My dog is named Mochi."}],
            ),
            Document(
                id="doc-bob",
                content="My cat is named Yuzu.",
                user_id="bob",
                timestamp="2026-01-11T10:00:00Z",
            ),
        ]
    )

    alice_docs, alice_raw = provider.retrieve("Mochi Yuzu", k=5, user_id="alice")
    bob_docs, bob_raw = provider.retrieve("Mochi Yuzu", k=5, user_id="bob")

    assert len(alice_docs) == 1
    assert "Mochi" in alice_docs[0].content
    assert alice_docs[0].source_ids == ["doc-alice"]
    assert alice_raw is not None and alice_raw["witness_ids"] == [1]

    assert len(bob_docs) == 1
    assert "Yuzu" in bob_docs[0].content
    assert bob_docs[0].source_ids == ["doc-bob"]
    assert bob_raw is not None and bob_raw["witness_ids"] == [1]

    provider.cleanup()


def test_retrieve_forwards_query_timestamp_and_guards_empty_chunk(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_bin = _make_fake_binary(tmp_path)
    provider = ShiluMemoryProvider(binary=str(fake_bin))
    provider.prepare(tmp_path / "store", reset=True)
    unit_dir = provider._unit_dir("alice")
    unit_dir.mkdir(parents=True)
    (unit_dir / "canonical.db").write_text("", encoding="utf-8")
    (unit_dir / "trust").mkdir()

    seen_locate_reqs: list[dict] = []

    def fake_run(cmd, *, input=None, **_kw):
        subcmd = cmd[cmd.index("--allow") + 2]
        if subcmd == "locate":
            req = json.loads(input or "{}")
            seen_locate_reqs.append(req)
            return subprocess.CompletedProcess(
                cmd,
                0,
                stdout=json.dumps({"cursor": "c1", "evidence": [{"w": 1, "source": "s1", "quote_sha256": "0" * 64}]}),
                stderr="",
            )
        if subcmd == "open":
            empty_sha = hashlib.sha256(b"").hexdigest()
            return subprocess.CompletedProcess(
                cmd,
                0,
                stdout=json.dumps(
                    {
                        "cursor": "c1",
                        "evidence": [
                            {
                                "w": 1,
                                "derived": False,
                                "offset": 0,
                                "length": 0,
                                "total_bytes": 10,
                                "range_sha256": empty_sha,
                                "quote_sha256": "0" * 64,
                                "text": "",
                            }
                        ],
                    }
                ),
                stderr="",
            )
        return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="bad cmd")

    monkeypatch.setattr(subprocess, "run", fake_run)
    with pytest.raises(RuntimeError, match="Empty chunk returned"):
        provider.retrieve("hello", k=5, user_id="alice", query_timestamp="2026-01-10T09:00:00Z")

    assert len(seen_locate_reqs) == 1
    assert seen_locate_reqs[0]["time_to"] == 1768035600_000_000
    provider.cleanup()
