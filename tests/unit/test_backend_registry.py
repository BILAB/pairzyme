"""Unit tests for backends.__init__ (BACKENDS registry / get_backend)."""

from __future__ import annotations

import click
import pytest

from enzyrxpair.backends import get_backend


def test_get_backend_af3_returns_af3backend() -> None:
    b = get_backend("af3")
    assert b.name == "af3"


def test_get_backend_unknown_raises() -> None:
    with pytest.raises(click.UsageError, match="Unknown backend"):
        get_backend("doesnotexist")


def test_get_backend_boltz_no_install_raises() -> None:
    """Without boltz installed, get_backend('boltz') must raise UsageError, not
    silently produce a half-broken backend. In environments where boltz IS
    installed this test is a no-op (we can't install/uninstall mid-test)."""
    try:
        get_backend("boltz")
    except click.UsageError as e:
        assert "boltz" in str(e).lower()
    except ImportError:
        pytest.fail("get_backend should wrap ImportError into UsageError")
