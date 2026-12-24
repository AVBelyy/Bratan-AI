"""A model's answer as it arrives over HTTP, for the event loop."""

import asyncio
import threading


class EventStream:
    """Read a blocking server-sent event stream on one thread and pass events to the loop."""

    def __init__(self, events):
        self.events = events
        self.loop = asyncio.get_running_loop()
        self.queue = asyncio.Queue()
        self.stopped = threading.Event()
        threading.Thread(target=self.pump, name="model-events", daemon=True).start()

    def put(self, item):
        try:
            self.loop.call_soon_threadsafe(self.queue.put_nowait, item)
        except RuntimeError:  # The event loop closed; nobody reads the rest.
            self.stopped.set()

    def pump(self):
        try:
            for event in self.events:
                if self.stopped.is_set():
                    break
                self.put((event, None))
        except Exception as error:  # noqa: BLE001 - raised again on the event loop
            self.put((None, error))
        finally:
            self.events.close()
            self.put((None, None))

    async def next(self):
        event, error = await self.queue.get()
        if error is not None:
            raise error
        return event

    def stop(self):
        # An abandoned request finishes its current read in the background.
        self.stopped.set()

    def abandon(self, spent):
        """Nobody reads on, and nothing says what the response used."""
        self.stop()
        spent(None)
