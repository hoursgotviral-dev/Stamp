"""Network helpers for reliable outbound HTTPS on dual-stack Windows hosts."""

from __future__ import annotations

import os
import socket
import threading

_INSTALLED = False
_LOCK = threading.Lock()


def enable_ipv4_first() -> None:
    """Order AF_INET ahead of AF_INET6 in socket.getaddrinfo when enabled.

    Prevents ~40s stalls on networks where Google IPv6 routes blackhole while
    preserving IPv6 fallback on IPv6-only environments.
    """
    global _INSTALLED
    if os.getenv("PREFER_IPV4", "1").strip().lower() in {"0", "false", "no"}:
        return
    with _LOCK:
        if _INSTALLED:
            return
        orig_getaddrinfo = socket.getaddrinfo

        def _ipv4_first_getaddrinfo(*args, **kwargs):
            results = orig_getaddrinfo(*args, **kwargs)
            ipv4 = [r for r in results if r[0] == socket.AF_INET]
            ipv6 = [r for r in results if r[0] != socket.AF_INET]
            return ipv4 + ipv6 if ipv4 else results

        socket.getaddrinfo = _ipv4_first_getaddrinfo  # type: ignore[assignment]
        _INSTALLED = True
