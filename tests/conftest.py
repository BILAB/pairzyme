"""pytest configuration shared across tests/ tree.

Adds a ``--fast`` flag (workspace-wide convention from CLAUDE.md) that
deselects tests marked ``@pytest.mark.slow``. Used by CI matrix and local
quick runs (``pytest -q --fast``).
"""

from __future__ import annotations

import pytest


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--fast",
        action="store_true",
        default=False,
        help="skip tests marked @pytest.mark.slow (workspace convention)",
    )


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line(
        "markers", "slow: deselected when --fast is passed"
    )


def pytest_collection_modifyitems(
    config: pytest.Config, items: list[pytest.Item]
) -> None:
    if not config.getoption("--fast"):
        return
    skip_slow = pytest.mark.skip(reason="--fast: skipping @pytest.mark.slow")
    for item in items:
        if "slow" in item.keywords:
            item.add_marker(skip_slow)
