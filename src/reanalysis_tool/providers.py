"""The model services that this tool can call.

The tool itself calls a model to check code against the plan, to summarize the
plan, and to parse the plan.  All three calls use the service that a person names
in ``config.yaml``, so that nobody has to edit the source code to change it.
"""
from __future__ import annotations

from typing import NamedTuple


class Service(NamedTuple):
    """Where to send requests, and which environment variable holds the key."""
    base_url: str
    api_key_env: str


KNOWN_SERVICES = {
    "openrouter": Service("https://openrouter.ai/api/v1", "OPENROUTER_API_KEY"),
    "lumen": Service("https://lumen.computes.illinois.edu/v1", "LUMEN_API_KEY"),
}


def find_service(
    provider: str, base_url: str | None = None, api_key_env: str | None = None,
) -> Service:
    """Return the service that the ``llm`` settings in ``config.yaml`` describe.

    Settings that leave any doubt raise a ValueError.  A guess could send the plan,
    or a key, to the wrong service, and nobody would notice.
    """
    # This check comes first.  A person who adds an address but leaves the original
    # provider name should hear about the name, not about a missing key name.
    if provider in KNOWN_SERVICES:
        if base_url or api_key_env:
            raise ValueError(
                f"llm.provider is {provider!r}, whose address and key name are built in. "
                "To use another service, change llm.provider to a different name. "
                f"To use {provider}, remove base_url and api_key_env."
            )
        return KNOWN_SERVICES[provider]

    # Both settings are needed.  Without base_url, the OpenAI client would send the
    # key to OpenAI.
    if not (base_url and api_key_env):
        known = ", ".join(sorted(KNOWN_SERVICES))
        raise ValueError(
            f"llm.provider is {provider!r}, but the tool knows only these names: {known}. "
            "To use another service, set both base_url (its address) and api_key_env "
            "(the environment variable that holds your key) under llm."
        )
    return Service(base_url, api_key_env)
