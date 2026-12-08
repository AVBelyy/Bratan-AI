"""Reference Linux satellite for testing a mic/playback device pair."""

import argparse
import asyncio
import json
import ssl
from contextlib import suppress
from pathlib import Path
from urllib.parse import urlsplit

from websockets.asyncio.client import connect
from websockets.exceptions import WebSocketException

RATE = "24000"
FRAME = 1920  # 40 ms of mono, signed 16-bit PCM
PROTOCOL = "bratan-satellite.v1"


async def alsa(program, device, **pipes):
    return await asyncio.create_subprocess_exec(
        program, "-q", "-D", device, "-t", "raw", "-f", "S16_LE", "-c", "1", "-r", RATE,
        **pipes,
    )


async def stop(process):
    if process and process.returncode is None:
        with suppress(ProcessLookupError):
            process.terminate()
        try:
            await asyncio.wait_for(process.wait(), timeout=1)
        except TimeoutError:
            with suppress(ProcessLookupError):
                process.kill()
            await process.wait()


async def capture(socket, microphone):
    while True:
        frame = await microphone.stdout.readexactly(FRAME)
        await socket.send(frame)


async def listen(socket, device):
    playback = None
    try:
        async for message in socket:
            if isinstance(message, bytes):
                if playback is None:
                    playback = await alsa("aplay", device, stdin=asyncio.subprocess.PIPE)
                playback.stdin.write(message)
                await playback.stdin.drain()
            else:
                event = json.loads(message)
                match event.get("type"):
                    case "interrupt":
                        await stop(playback)
                        playback = None
                    case "review":
                        print("A change is waiting for confirmation in the Bratan dashboard.")
                    case "error":
                        raise RuntimeError(event["value"])
                    case "closed":
                        if playback:
                            playback.stdin.close()
                            await asyncio.wait_for(playback.wait(), timeout=4)
                        return
    finally:
        await stop(playback)


async def run(args):
    token_path = args.token_file
    if token_path.stat().st_mode & 0o077:
        raise ValueError("Set the satellite token file to mode 0600.")
    token = token_path.read_text().strip()
    url = urlsplit(args.url)
    if (url.scheme != "wss" or not url.hostname or url.username or url.password
            or url.path != "/audio" or url.query or url.fragment):
        raise ValueError("Use the wss:// server address ending in /audio.")
    context = ssl.create_default_context(cafile=args.ca_file)
    async with connect(
        args.url, ssl=context, proxy=None, subprotocols=[PROTOCOL], compression=None,
        additional_headers={"Authorization": "Bearer " + token}, open_timeout=5,
        close_timeout=1, max_size=2**19, max_queue=6,
    ) as socket:
        await socket.send(json.dumps({"type": "wake", "confidence": args.confidence}))
        event = json.loads(await asyncio.wait_for(socket.recv(), timeout=14))
        if event.get("type") == "skip":
            return
        if event.get("type") != "ready":
            raise RuntimeError(event.get("value") or "The satellite session was refused.")
        microphone = await alsa("arecord", args.capture, stdout=asyncio.subprocess.PIPE)
        tasks = [asyncio.create_task(capture(socket, microphone)),
                 asyncio.create_task(listen(socket, args.playback))]
        try:
            done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            for task in done:
                task.result()
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            await stop(microphone)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("url")
    parser.add_argument("--token-file", type=Path, required=True)
    parser.add_argument("--ca-file")
    parser.add_argument("--capture", default="default", help="Echo-cancelled ALSA capture device")
    parser.add_argument("--playback", default="default", help="ALSA playback device")
    parser.add_argument("--confidence", type=int, choices=range(1001), default=500, metavar="0..1000")
    args = parser.parse_args()
    try:
        asyncio.run(run(args))
    except (WebSocketException, TimeoutError, OSError, ValueError, RuntimeError, EOFError) as error:
        if isinstance(error, WebSocketException):
            parser.exit(1, "Bratan satellite could not establish or maintain the audio connection.\n")
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
