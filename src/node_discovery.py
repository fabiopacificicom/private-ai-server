"""Probe explicitly configured local peer addresses without network scanning."""

import ipaddress
import urllib.error
import urllib.request
from typing import Any
from urllib.parse import urlsplit


_LOCAL_NETWORKS = tuple(ipaddress.ip_network(network) for network in (
    "10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "127.0.0.0/8",
    "169.254.0.0/16", "fc00::/7", "fe80::/10", "::1/128",
))


def parse_nodes(value: str) -> list[str]:
    """Validate up to eight explicit local IP URLs, without credentials or paths."""
    nodes = [part.strip().rstrip("/") for part in value.split(";") if part.strip()]
    if len(nodes) > 8:
        raise ValueError("At most eight node URLs are allowed")
    for node in nodes:
        parsed = urlsplit(node)
        try:
            address = ipaddress.ip_address(parsed.hostname or "")
            port = parsed.port
        except ValueError as exc:
            raise ValueError("Node URLs must use explicit local IP addresses and valid ports") from exc
        if (parsed.scheme not in ("http", "https") or parsed.username or parsed.password
                or parsed.path not in ("", "/") or parsed.query or parsed.fragment
                or port == 0 or not any(address in network for network in _LOCAL_NETWORKS)):
            raise ValueError("Node URLs must be local HTTP(S) IP URLs without credentials or paths")
    return list(dict.fromkeys(nodes))


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Block redirect targets outside the explicitly configured peer."""

    def redirect_request(self, req: urllib.request.Request, fp: Any, code: int,
                         msg: str, headers: Any, newurl: str) -> None:
        """Do not follow peer redirects."""
        return None


def probe_node(url: str) -> dict[str, str]:
    """Check a configured peer's health without forwarding credentials or redirects."""
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect())
    try:
        with opener.open(url + "/health", timeout=2):
            return {"url": url, "status": "online"}
    except urllib.error.HTTPError as exc:
        return {"url": url, "status": "authentication required" if exc.code in (401, 403) else "unavailable"}
    except (urllib.error.URLError, TimeoutError, OSError):
        return {"url": url, "status": "unavailable"}
