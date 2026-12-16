"""Tests for 3D pipeline resource admission."""

import pipeline_resources
import asyncio
import pytest


def test_resource_shortage_checks_commit_and_vram(monkeypatch):
    class Cuda:
        @staticmethod
        def is_available():
            return True

        @staticmethod
        def mem_get_info():
            return (3 * 1024**3, 16 * 1024**3)

    monkeypatch.setattr(pipeline_resources.config, "torch", type("Torch", (), {"cuda": Cuda()})())
    monkeypatch.setattr(pipeline_resources, "available_system_memory", lambda: (8 * 1024**3, 2 * 1024**3))
    assert "commit" in pipeline_resources.resource_shortage()
    monkeypatch.setattr(pipeline_resources, "available_system_memory", lambda: (8 * 1024**3, 8 * 1024**3))
    assert "GPU" in pipeline_resources.resource_shortage()
    monkeypatch.setenv("PIPELINE_MIN_VRAM_MIB", "2048")
    assert pipeline_resources.resource_shortage() is None


def test_resource_wait_proceeds_when_headroom_returns(monkeypatch):
    results = iter(["GPU busy", None])
    monkeypatch.setattr(pipeline_resources, "resource_shortage", lambda: next(results))
    async def immediate_sleep(_):
        pass
    monkeypatch.setattr(pipeline_resources.asyncio, "sleep", immediate_sleep)
    async def run():
        await pipeline_resources.wait_for_resources(asyncio.get_running_loop().time() + 10)
    asyncio.run(run())


def test_resource_wait_reports_timeout(monkeypatch):
    monkeypatch.setattr(pipeline_resources, "resource_shortage", lambda: "Insufficient RAM")
    async def run():
        with pytest.raises(TimeoutError, match="Insufficient RAM"):
            await pipeline_resources.wait_for_resources(asyncio.get_running_loop().time())
    asyncio.run(run())
