"""A model's answer as it arrives over HTTP, for the event loop."""

import asyncio
import threading
from contextlib import suppress


class EventStream:
    """Read a blocking server-sent event stream on one thread and pass events to the loop. The
    thread reads to the end even if nobody listens any more: only there does the provider say
    what the answer cost."""

    def __init__(self, events):
        self.events = events
        self.loop = asyncio.get_running_loop()
        self.queue = asyncio.Queue()
        threading.Thread(target=self.pump, name="model-events", daemon=True).start()

    def put(self, item):
        with suppress(RuntimeError):  # The event loop closed.
            self.loop.call_soon_threadsafe(self.queue.put_nowait, item)

    def pump(self):
        try:
            for event in self.events:
                self.put((event, None))
        except Exception as error:  # noqa: BLE001 - raised again on the event loop
            self.put((None, error))
        finally:
            self.put((None, None))

    async def next(self):
        event, error = await self.queue.get()
        if error is not None:
            raise error
        return event
