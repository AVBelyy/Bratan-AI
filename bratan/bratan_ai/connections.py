"""HTTPS connections to a provider, kept between requests and opened ahead of them.

On HA Green a new one takes about 0.2 s, for which the user waits. It opens in the background as
soon as a request is known to come: when someone begins to speak or to write, or the model begins
to write the call of a tool.
"""

import ssl
import threading
from contextlib import suppress
from functools import cache
from time import monotonic

import requests
from urllib3.exceptions import ProtocolError

IDLE_SECONDS = 50  # A server or a router may have dropped a connection that was idle for longer.
OPEN_SECONDS = 20


client_tls = cache(ssl.create_default_context)


def tls(url: str) -> ssl.SSLContext | None:
    """The TLS settings for a WebSocket to a provider, the same for all. By default each makes its
    own, and reading the system's certificates for that holds up the event loop: on HA Green for
    about 60 ms."""
    return client_tls() if url.startswith("wss:") else None


class Connections:
    """Those to one provider. Requests run in threads, several at once."""

    def __init__(self):
        self.http = requests.Session()
        self.http.trust_env = False
        self.used = self.opened = -IDLE_SECONDS

    def send(self, method: str, address: str, *, again=True, **options) -> requests.Response:
        """A request. One that fails because the server had closed the kept connection is sent
        `again`. The response's new_connections says how many connections opened meanwhile: 0 for
        a kept one (approximate while other requests run beside it)."""
        if monotonic() - self.used > IDLE_SECONDS:
            self.http.close()
        self.used = monotonic()
        while True:
            before = self.made(address)
            try:
                response = self.http.request(method, address, allow_redirects=False, **options)
            except requests.ConnectionError as error:
                # Such a request fails before it reaches the server.
                if not again or not (error.args and isinstance(error.args[0], ProtocolError)):
                    raise
                again = False
            else:
                after = self.made(address)
                response.new_connections = (None if before is None or after is None
                                            else max(0, after - before))
                return response

    def made(self, address: str) -> int | None:
        """How many connections the pool has made so far."""
        try:
            pools = self.http.get_adapter(address).poolmanager.pools
            return sum(pools[key].num_connections for key in pools.keys())
        except (AttributeError, KeyError, TypeError):
            return None

    def open(self, address: str) -> None:
        """Have a connection ready for a request that comes soon."""
        if monotonic() - max(self.used, self.opened) < OPEN_SECONDS:
            return
        self.opened = monotonic()
        threading.Thread(target=self.knock, args=(address,), daemon=True).start()

    def knock(self, address: str) -> None:
        # Without a key: whatever the server answers, the connection stays open.
        with suppress(requests.RequestException):
            self.send("HEAD", address, timeout=5).close()
