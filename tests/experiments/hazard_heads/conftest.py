"""No test of the battery waits on the memory of the machine it runs on."""

from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def plenty_of_memory(monkeypatch: pytest.MonkeyPatch) -> None:
    """The free memory a fit waits for is always there, unless a test gives its own reader."""
    from structure_from_embeddings.experiments.hazard_heads import work

    monkeypatch.setattr(work, "default_free", lambda: 999.0)
