import argparse
import json
import os
from pathlib import Path

import uvicorn

from .options import Options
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
    path = Path("/data/options.json")
    satellite_tls = None
    options = Options.load(json.loads(path.read_text()) if not args.demo and path.exists() else {})
    if options.satellite_listener:
        cert = Path("/ssl/bratan-satellite.pem")
        satellite_tls = (
            (cert, Path("/ssl/bratan-satellite.key")) if cert.is_file()
            else (Path("/ssl/fullchain.pem"), Path("/ssl/privkey.pem"))
        )
    uvicorn.run(
        create_app(args.data or Path(".local" if args.demo else "/data"), token or "",
                   demo=args.demo, satellite_tls=satellite_tls, options=options),
        host="127.0.0.1" if args.demo else "0.0.0.0",
        port=args.port or (8080 if args.demo else 8099),
        proxy_headers=False,
        access_log=False,
        server_header=False,
        ws="websockets-sansio",
        ws_max_size=16_384,
        ws_max_queue=8,
        # Home Assistant kills an app that is not gone 10 s after it was asked to stop.
        timeout_graceful_shutdown=5,
    )


if __name__ == "__main__":
    main()
