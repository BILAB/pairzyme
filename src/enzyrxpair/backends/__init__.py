"""Backend dispatch layer.

Backends register a name (``"af3"`` / ``"boltz"``) and the ``predict`` /
``collect`` sub-commands look them up via :func:`get_backend`.

Imports are deferred per backend so that ``enzyrxpair --help`` and
``enzyrxpair map`` do not require any backend to be installed. A core-only
``pip install enzyrxpair`` stays usable.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import click

if TYPE_CHECKING:
    from .base import Backend


def get_backend(name: str) -> "Backend":
    """Return a Backend instance for ``name``, raising UsageError on misconfig."""
    if name == "af3":
        from .af3 import AF3Backend

        return AF3Backend()
    if name == "boltz":
        try:
            from .boltz import BoltzBackend  # type: ignore[import-not-found]
        except ImportError as e:
            raise click.UsageError(
                "boltz backend not available. Install with "
                'pip install -e "enzyrxpair[boltz] @ git+https://github.com/<owner>/enzyrxpair.git"'
            ) from e
        return BoltzBackend()
    raise click.UsageError(
        f"Unknown backend: {name!r} (known: af3, boltz)"
    )


__all__ = ["get_backend"]
