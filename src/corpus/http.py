"""Polite HTTP for corpus building: at most one request per second per host, retries on 429/5xx.

TLS verification is always on. On Windows, Python can fail to verify a host whose root certificate Windows has
not installed yet (Windows fetches some roots on demand; Python cannot trigger that). In that case point
SSL_CERT_FILE at a CA bundle, e.g. Git for Windows' mingw64/etc/ssl/certs/ca-bundle.crt. Colab needs nothing.
"""
from __future__ import annotations

import os
import ssl
import time
import urllib.error
import urllib.parse
import urllib.request

# Generic client name on purpose: no personal or project details are sent to third-party sites.
USER_AGENT = os.environ.get("CORPUS_USER_AGENT", "verse-corpus-builder/0.1 (non-commercial research)")
MIN_INTERVAL_S = 1.0
RETRY_STATUS = {429, 500, 502, 503, 504}
_last_request: dict[str, float] = {}


def _wait_turn(host: str) -> None:
    wait = MIN_INTERVAL_S - (time.monotonic() - _last_request.get(host, -1e9))
    if wait > 0:
        time.sleep(wait)
    _last_request[host] = time.monotonic()


def http_get(url: str, params: dict | None = None, retries: int = 4, timeout: float = 60) -> bytes:
    if params:
        url = f"{url}?{urllib.parse.urlencode(params)}"
    host = urllib.parse.urlsplit(url).netloc
    for attempt in range(retries + 1):
        _wait_turn(host)
        request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return response.read()
        except urllib.error.HTTPError as e:
            if e.code not in RETRY_STATUS or attempt == retries:
                raise
            retry_after = e.headers.get("Retry-After", "")
            time.sleep(float(retry_after) if retry_after.isdigit() else 2 ** (attempt + 1))
        except urllib.error.URLError as e:
            if isinstance(e.reason, ssl.SSLCertVerificationError):
                raise RuntimeError(f"TLS verification failed for {host}; see the SSL_CERT_FILE note in "
                                   f"src/corpus/http.py") from e
            if attempt == retries:
                raise
            time.sleep(2 ** (attempt + 1))
        except TimeoutError:
            if attempt == retries:
                raise
            time.sleep(2 ** (attempt + 1))
    raise AssertionError("unreachable")
