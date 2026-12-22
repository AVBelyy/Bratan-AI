#!/usr/bin/env python3
"""Isolated, metered Google Maps smoke test. No HA or LLM calls; no raw results or keys logged."""

import argparse
import asyncio
import logging
import sys
import tempfile
from pathlib import Path
from time import monotonic

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bratan"))

from bratan_ai.errors import AppError  # noqa: E402
from bratan_ai.google_maps import GoogleMaps, MapsTurn  # noqa: E402
from bratan_ai.store import Store  # noqa: E402


async def check(key_file: Path) -> bool:
    key = key_file.expanduser().read_text().strip()
    with tempfile.TemporaryDirectory(prefix="bratan-google-maps-") as directory:
        store = Store(Path(directory))
        store.replace_maps_key(key)
        client = GoogleMaps(store)
        passed = True
        started = monotonic()
        try:
            # Two public-place candidates plus walking routes to each, never the user's home.
            places = await MapsTurn(client, 3).places(
                ("coffee shops", "Bryant Park, New York, United States", 2, False, 15), None
            )
            rows = places["data"]["places"]
            checked = sum(p["reachability"]["status"] != "unverified" for p in rows)
            print(f"Places: {places['status']}; {len(rows)} candidates; {checked} routes verified; "
                  f"{int((monotonic() - started) * 1000)} ms")
            passed &= bool(rows) and checked > 0
        except AppError as error:
            print(f"Places: {error} ({error.code or 'error'})")
            passed = False
        started = monotonic()
        try:
            # Current conditions also resolve the local date; tomorrow is a second request.
            weather = await MapsTurn(client, 2).weather(
                ("Tokyo, Japan", [(None, None), (1, None)]), None
            )
            rows = weather["data"]["results"]
            successful = sum("weather" in row for row in rows)
            print(f"Weather: {weather['status']}; {successful}/{len(rows)} times resolved; "
                  f"timezone present: {bool(weather['data']['timezone'])}; "
                  f"{int((monotonic() - started) * 1000)} ms")
            passed &= weather["status"] == "ok" and successful == 2
        except AppError as error:
            print(f"Weather: {error} ({error.code or 'error'})")
            passed = False
        counts = {sku: row["calls"] for sku, row in store.maps_usage().items()}
        print("Attempted calls by SKU:", counts)
        return passed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--key-file", type=Path, required=True,
                        help="File containing an experimental Google Maps API key")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        passed = asyncio.run(check(args.key_file))
    except (OSError, AppError) as error:
        print(f"Smoke test could not start: {type(error).__name__}", file=sys.stderr)
        passed = False
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
