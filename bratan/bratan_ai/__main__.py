import argparse
import json
import os
from pathlib import Path

import uvicorn

from .journal import TRACE_RETENTION
from .web import create_app


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the Братан AI Home Assistant app.")
    parser.add_argument("--demo", action="store_true", help="Run a loopback-only synthetic demo.")
    parser.add_argument("--data", type=Path, help="Directory for local settings and usage.")
    parser.add_argument("--port", type=int)
    args = parser.parse_args()
    token = os.getenv("SUPERVISOR_TOKEN")
    if not args.demo and not token:
        parser.error("Run inside Home Assistant Supervisor, or use --demo.")
    options = Path("/data/options.json")
    satellite_tls = None
    config = json.loads(options.read_text()) if not args.demo and options.exists() else {}
    if config.get("satellite_listener") is True:
        cert = Path("/ssl/bratan-satellite.pem")
        satellite_tls = (
            (cert, Path("/ssl/bratan-satellite.key")) if cert.is_file()
            else (Path("/ssl/fullchain.pem"), Path("/ssl/privkey.pem"))
        )
    uvicorn.run(
        create_app(args.data or Path(".local" if args.demo else "/data"), token or "",
                   demo=args.demo, satellite_tls=satellite_tls,
                   trace_ttl=config.get("trace_ttl", TRACE_RETENTION),
                   reply_voice_id=config.get("reply_voice_id", ""),
                   reply_voice_prompt=config.get("reply_voice_prompt", ""),
                   reply_voice_key_import=Path("/ssl/bratan-reply-voice-import.key")),
        host="127.0.0.1" if args.demo else "0.0.0.0",
        port=args.port or (8080 if args.demo else 8099),
        proxy_headers=False,
        access_log=False,
        server_header=False,
        ws="websockets-sansio",
        ws_max_size=16_384,
        ws_max_queue=8,
    )


if __name__ == "__main__":
    main()
