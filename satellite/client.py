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

MIC_RATE = "16000"
PLAYBACK_RATE = "24000"
FRAME = 1280  # 40 ms of mono, signed 16-bit PCM
MAX_PLAYBACK_BYTES = int(PLAYBACK_RATE) * 2 * 100
PROTOCOL = "bratan-satellite.v2"


async def alsa(program, device, rate, **pipes):
    return await asyncio.create_subprocess_exec(
        program, "-q", "-D", device, "-t", "raw", "-f", "S16_LE", "-c", "1", "-r", rate,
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


async def conversation(socket, args):
    microphone = None
    playback = None
    pcm = bytearray()
    capture_task = None

    async def start_listening():
        if microphone is not None:
            await socket.send("listen")
        device = await alsa("arecord", args.capture, MIC_RATE, stdout=asyncio.subprocess.PIPE)
        return device, asyncio.create_task(capture(socket, device))

    try:
        microphone, capture_task = await start_listening()
        async for message in socket:
            if isinstance(message, bytes):
                if len(message) % 2 or len(pcm) + len(message) > MAX_PLAYBACK_BYTES:
                    raise ValueError("Invalid or excessive Bratan playback audio.")
                pcm.extend(message)
                continue
            event = json.loads(message)
            match event.get("type"):
                case "processing":
                    capture_task.cancel()
                    await asyncio.gather(capture_task, return_exceptions=True)
                    await stop(microphone)
                case "reply":
                    pcm.clear()
                case "audio_end":
                    if not pcm:
                        raise ValueError("Bratan sent an empty reply.")
                    playback = await alsa(
                        "aplay", args.playback, PLAYBACK_RATE, stdin=asyncio.subprocess.PIPE,
                    )
                    async with asyncio.timeout(len(pcm) / (int(PLAYBACK_RATE) * 2) + 10):
                        await playback.communicate(bytes(pcm))
                    if playback.returncode:
                        raise RuntimeError("The audio player could not finish the reply.")
                    pcm.clear()
                    playback = None
                    await socket.send("playback_finished")
                    microphone, capture_task = await start_listening()
                case "no_speech":
                    microphone, capture_task = await start_listening()
                case "review":
                    print("A change is waiting for confirmation in the Bratan dashboard.")
                case "error":
                    raise RuntimeError(event["value"])
                case "closed":
                    return
    finally:
        if capture_task is not None:
            capture_task.cancel()
            await asyncio.gather(capture_task, return_exceptions=True)
        await stop(microphone)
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
        await conversation(socket, args)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("url")
    parser.add_argument("--token-file", type=Path, required=True)
    parser.add_argument("--ca-file")
    parser.add_argument("--capture", default="default", help="ALSA capture device")
    parser.add_argument("--playback", default="default", help="ALSA playback device")
    parser.add_argument(
        "--confidence", type=int, choices=range(1001), default=500, metavar="0..1000",
    )
    args = parser.parse_args()
    try:
        asyncio.run(run(args))
    except (WebSocketException, TimeoutError, OSError, ValueError, RuntimeError, EOFError) as error:
        if isinstance(error, WebSocketException):
            parser.exit(1, "Bratan satellite audio connection failed.\n")
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
