"""Import the normal package registry and instantiate one unprepared provider.

This checks the additive registry import/key rather than the official wrapper.
It never prepares a store, ingests text, retrieves, scores, or runs a test suite.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib
import importlib.machinery
import importlib.metadata
import json
from pathlib import Path
import sqlite3
import sys


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--core", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    runtime, core = args.runtime.resolve(), args.core.resolve()
    require(not args.report.exists(), "Fresh smoke receipt required; no repeat")
    plan = json.loads(args.plan.read_bytes())
    for relative, expected in plan["core_source_hashes"].items():
        require(sha(core / "src/memory_book" / relative) == expected, "Current native source differs from actual official plan")
    sys.path.insert(0, str(runtime / "src"))
    import memory_book
    from memory_book import _native, _text_backend
    require(Path(memory_book.__file__).resolve() == core / "src/memory_book/__init__.py", "Wrong installed native package")
    require(_text_backend.BACKEND_NAME == "native" and
            isinstance(_native.__spec__.loader, importlib.machinery.ExtensionFileLoader) and
            Path(_native.__file__).resolve().is_relative_to(core / "src/memory_book"), "Current compiled native backend required")
    from memory_bench.memory import REGISTRY, get_memory_provider
    from memory_bench.memory.ai_memory_book_sections_batched import AIMemoryBookSectionsBatchedProvider
    provider = get_memory_provider("ai-memory-book-sections-batched")
    require(REGISTRY["ai-memory-book-sections-batched"] is AIMemoryBookSectionsBatchedProvider and
            type(provider) is AIMemoryBookSectionsBatchedProvider, "Normal registry resolves another provider")
    require(provider.name == "ai-memory-book-sections-batched" and provider.variant == "sections-batched" and
            provider._path is None, "Provider identity differs or constructor prepared a store")
    origins = {}
    for entry in plan["provider_files"]:
        name = entry["target"].removeprefix("src/").removesuffix(".py").replace("/", ".")
        module = importlib.import_module(name)
        actual = Path(module.__file__).resolve()
        require(actual == runtime / entry["target"] and sha(actual) == entry["sha256"], "Portable module differs from actual official source")
        origins[name] = {"path": str(actual), "sha256": sha(actual)}
    registry = importlib.import_module("memory_bench.memory")
    registry_path = Path(registry.__file__).resolve()
    require(registry_path == runtime / "src/memory_bench/memory/__init__.py", "Wrong normal registry origin")
    report = {
        "status": "PASS_NORMAL_REGISTRY_IMPORT_AND_INSTANCE_ONLY", "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version, "sqlite": sqlite3.sqlite_version, "tiktoken": importlib.metadata.version("tiktoken"),
        "memory_book_module": str(Path(memory_book.__file__).resolve()), "native_backend": _text_backend.BACKEND_NAME,
        "native_extension": str(Path(_native.__file__).resolve()), "native_extension_sha256": sha(_native.__file__),
        "registry_path": str(registry_path), "registry_sha256": sha(registry_path), "registry_keys": sorted(REGISTRY),
        "provider_class": provider.__class__.__module__ + "." + provider.__class__.__name__,
        "provider_name": provider.name, "provider_variant": provider.variant,
        "module_origins": origins, "official_plan_sha256": sha(args.plan), "script_sha256": sha(__file__),
        "provider_instances": 1, "prepare_calls": 0, "ingestion_calls": 0, "retrieval_calls": 0,
        "scorer_calls": 0, "unit_test_suite_runs": 0, "timing_experiment_runs": 0,
        "official_cli_wrapper_imported": False,
        "scope": "One ordinary package import/registry lookup/constructor after the two-line registration change. Uses actual current native code. No prepared store, benchmark data, retrieval, scoring, or performance experiment.",
    }
    args.report.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
