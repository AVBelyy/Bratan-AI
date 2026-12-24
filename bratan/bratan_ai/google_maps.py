"""Google Maps Experience agent tools: bounded, public requests; no raw result persistence."""

import asyncio
import json
import logging
import math
import re
from datetime import UTC, date, datetime, timedelta
from threading import local as thread_local
from time import monotonic
from urllib.parse import urlsplit
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import requests

from .errors import AppError
from .toolkit import ASIDE, NULL_STRING, STRING, Tool, function, object_schema
from .units import CELSIUS, FAHRENHEIT, Units, convert

BASE = "https://mapstools.googleapis.com/v1:"
LOGGER = logging.getLogger("uvicorn.error").getChild("google_maps")
HOME = "$home"
MAPS_NAMES = frozenset(("search_places", "lookup_weather"))
METRIC = Units(CELSIUS, "metric")
HTTP = thread_local()
MAX_RESPONSE_BYTES = 512_000
TURN_TIMEOUT_SECONDS = 15
NULL_INT = {"type": ["integer", "null"]}
NUM = {"type": "number"}
BOOL = {"type": "boolean"}
WHEN = object_schema(
    {"day": {"anyOf": [STRING, {"type": "integer"}, {"type": "null"}]}, "hour": NULL_INT}
)
SOURCE = object_schema({"title": STRING, "url": STRING})
NULL_SOURCE = {"anyOf": [SOURCE, {"type": "null"}]}
WALK = object_schema(
    {
        "status": STRING,
        "distance_m": NULL_INT,
        "distance_mi": {"type": ["number", "null"]},
        "duration_s": {"type": ["number", "null"]},
        "source": NULL_SOURCE,
    },
    required=["status", "duration_s", "source"],
)
PLACE = object_schema(
    {
        "index": {"type": "integer"},
        "maps_url": NULL_STRING,
        "source": NULL_SOURCE,
        "reachability": {"anyOf": [WALK, {"type": "null"}]},
    }
)
WEATHER_FIELDS = {
    "time": STRING,
    "condition": STRING,
    **{
        name: NUM
        for name in (
            *(f"{name}_{unit}" for unit in "cf" for name in (
                "temperature", "feels_like", "min_temperature", "max_temperature",
                "min_feels_like", "max_feels_like", "heat_index", "max_heat_index")),
            *(f"{name}_water_equivalent_{unit}" for unit in ("mm", "in")
              for name in ("rain", "snow")),
            *(f"wind_{name}_{unit}" for unit in ("kmh", "mph") for name in ("speed", "gust")),
            "pressure_hpa",
            "pressure_inhg",
            "precipitation_probability_pct",
            "wind_direction_deg",
            "humidity_pct",
            "cloud_cover_pct",
            "thunderstorm_probability_pct",
            "uv_index",
        )
    },
    **{name: STRING for name in ("precipitation_type", "sunrise", "sunset", "moon_phase")},
    **{name: {"type": "array", "items": STRING} for name in ("moonrise", "moonset")},
    "source": NULL_SOURCE,
}
WEATHER_ITEM = object_schema(
    {
        "requested": WHEN,
        "weather": object_schema(WEATHER_FIELDS, required=["source"]),
        "error": NULL_STRING,
    },
    required=["requested", "error"],
)


def output(data):
    return object_schema(
        {"status": STRING, "error": NULL_STRING, "data": {"anyOf": [data, {"type": "null"}]}}
    )


MAPS_TOOLS = (
    Tool(
        function(
            "search_places",
            "Find public places and businesses. Form a concise natural search query; rephrase, "
            "translate and correct spelling as appropriate. Keep the place type/name and criteria "
            "such as open now or specific amenities. For a nearest/closest request, explicitly "
            "include the closest-place criterion in query even when near is set: near identifies "
            "the origin, not distance ranking. Do not include private home data, memories or "
            "unrelated conversation details. Put the origin in near and hard walking limits in "
            "max_walk_minutes, not in query. "
            "near: '$home' for implicit local requests, an explicit public anchor, or null "
            "if query specifies the location. limit: null for default (1-10). extended_details "
            "only for qualitative or specialized details. max_walk_minutes: null unless a "
            "walking limit is requested; requires near. Cite sources.",
            {
                "query": STRING,
                "near": NULL_STRING,
                "limit": NULL_INT,
                "extended_details": BOOL,
                "max_walk_minutes": NULL_INT,
                "spoken": ASIDE,
            },
        ),
        requires=("google_maps",), optional=True, public=True, aside=True,
        output=output(
            object_schema(
                {
                    "summary": STRING,
                    "places": {"type": "array", "items": PLACE},
                    "warnings": {"type": "array", "items": STRING},
                }
            )
        ),
    ),
    Tool(
        function(
            "lookup_weather",
            "Get current, hourly or daily weather. location: '$home' for local requests, otherwise "
            "a user-provided place. times: day is YYYY-MM-DD or an integer offset from the "
            "location's today (0=today); hour is 0-23 or null for the whole day. Both null means "
            "now. Use a public location relevant to the request; translations and spelling "
            "corrections are allowed. Do not include private home or conversation data in the "
            "location; use '$home' for the configured default location. Cite sources.",
            {"location": STRING, "times": {"type": "array", "items": WHEN}},
        ),
        requires=("google_maps",), optional=True, public=True,
        output=output(
            object_schema(
                {
                    "timezone": NULL_STRING,
                    "results": {"type": "array", "items": WEATHER_ITEM},
                }
            )
        ),
    ),
)


def result(status, data=None, error=None):
    return {"status": status, "error": error, "data": data}


def trace_result(name, value):
    """Persist operational diagnostics, never the Maps Content passed to the model.

    Errors are authored by our adapter/dispatcher, not the Google response body.
    Use an explicit allowlist for aggregate metadata; new provider data is omitted by default.
    """
    trace = {"status": value.get("status"), "error": value.get("error")}
    data = value.get("data")
    if data is None:
        return {**trace, "data": None}
    diagnostics = {}
    if name == "search_places":
        places = data["places"]
        checks = [p["reachability"] for p in places if p["reachability"] is not None]
        diagnostics = {
            "place_count": len(places),
            "summary_present": bool(data["summary"]),
            "walking_checks": {status: sum(c["status"] == status for c in checks)
                               for status in ("within_limit", "outside_limit", "unverified")},
        }
    elif name == "lookup_weather":
        rows = data["results"]
        diagnostics = {
            "lookup_count": len(rows),
            "successful_count": sum("weather" in row for row in rows),
            "timezone_resolved": bool(data["timezone"]),
            "failed_lookups": [{"requested": row["requested"], "error": row["error"]}
                               for row in rows if row["error"] is not None],
        }
    return {**trace, "data": diagnostics,
            "content": "[omitted Google Maps data: provider retention restrictions]"}


def search_text(value, *, optional=False, home=False):
    if value is None and optional:
        return None
    if not isinstance(value, str) or not 1 <= len(value.strip()) <= 400:
        raise AppError("Choose a short public place or search query.")
    value = value.strip()
    if home and value == HOME:
        return value
    if not any(character.isalnum() for character in value):
        raise AppError("Choose a short public place or search query.")
    return value


def integer(value, low, high, *, optional=True):
    if value is None and optional:
        return None
    if type(value) is not int or not low <= value <= high:
        raise AppError(f"Choose an integer between {low} and {high}.")
    return value


def validate_places(args):
    query = search_text(args.get("query"))
    near = search_text(args.get("near"), optional=True, home=True)
    limit = integer(args.get("limit"), 1, 10) or 5
    walking = integer(args.get("max_walk_minutes"), 1, 1440)
    extended = args.get("extended_details")
    if type(extended) is not bool or walking is not None and near is None:
        raise AppError("Specify an exact origin for a walking limit and choose extended_details.")
    return query, near, limit, extended, walking


def validate_weather(args):
    location = search_text(args.get("location"), home=True)
    times = args.get("times")
    if not isinstance(times, list) or not 1 <= len(times) <= 24:
        raise AppError("Choose 1–24 current, daily or hourly weather lookups.")
    parsed = []
    for value in times:
        if not isinstance(value, dict) or set(value) != {"day", "hour"}:
            raise AppError("Each weather time needs day and hour.")
        day, hour = value["day"], integer(value["hour"], 0, 23)
        if day is None:
            if hour is not None:
                raise AppError("An hourly lookup requires a date or day offset.")
        elif type(day) is int:
            integer(day, -2, 10, optional=False)
        elif isinstance(day, str) and re.fullmatch(r"\d{4}-\d{2}-\d{2}", day):
            try:
                date.fromisoformat(day)
            except ValueError as error:
                raise AppError("Choose a valid calendar date.") from error
        else:
            raise AppError("Use YYYY-MM-DD, a relative integer day, or null for now.")
        item = (day, hour)
        if item not in parsed:
            parsed.append(item)
    return location, parsed


def obj(value):
    return value if isinstance(value, dict) else {}


def num(value):
    return value if type(value) in (int, float) and math.isfinite(value) else None


def url(value):
    if isinstance(value, str) and len(value) <= 2000:
        try:
            parts = urlsplit(value)
            if parts.scheme == "https" and parts.hostname and not parts.username:
                return value
        except ValueError:
            pass
    return None


def source(value):
    value = obj(value)
    if (link := url(value.get("url"))) and isinstance(value.get("title"), str):
        return {"title": value["title"][:250], "url": link}
    return None


def lat_lng(coords):
    return {"latitude": coords[0], "longitude": coords[1]}


def home_address(location):
    if location is None:
        return ""
    fields = location.user_location
    return ", ".join(
        dict.fromkeys(
            value
            for value in (
                location.landmark,
                location.neighborhood,
                fields.get("city"),
                fields.get("region"),
                fields.get("country"),
            )
            if value
        )
    )


def waypoint(place, home_location):
    if place != HOME:
        return {"address": place}
    if home_location is not None and home_location.coordinates is not None:
        return {"latLng": lat_lng(home_location.coordinates)}
    if address := home_address(home_location):
        return {"address": address}
    raise AppError(
        "Ask for a public city or nearby landmark; default location is unavailable.",
        code="needs_location",
    )


def timezone(value):
    try:
        return ZoneInfo(value) if isinstance(value, str) and value else None
    except ZoneInfoNotFoundError, ValueError:
        return None


def local_time(value, zone):
    if not isinstance(value, str):
        return None
    try:
        dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            return None
        return dt.astimezone(zone).isoformat() if zone else dt.isoformat()
    except ValueError:
        return None


# How a key of a result names the unit of its number.
ENDINGS = {CELSIUS: "c", FAHRENHEIT: "f", "mm": "mm", "in": "in", "km/h": "kmh", "mph": "mph",
           "hPa": "hpa", "inHg": "inhg"}


def weather_value(body, zone, units):
    # New responses have a weather container; older responses expose these fields at the top.
    data = obj(body.get("weather")) or body
    result = {"source": source(data.get("attribution") or body.get("attribution"))}

    def measured(name, value, unit, device_class):
        if (value := num(value)) is not None:
            to = units.told(unit, device_class)
            result[f"{name}_{ENDINGS[to]}"] = convert(value, unit, to)

    if stamp := local_time(data.get("dateTime"), zone):
        result["time"] = stamp
    elif civil := obj(data.get("date")):
        try:
            result["time"] = date(civil["year"], civil["month"], civil["day"]).isoformat()
        except KeyError, ValueError, TypeError:
            pass
    cond = obj(data.get("weatherCondition"))
    if isinstance(condition := obj(cond.get("description")).get("text") or cond.get("type"), str):
        result["condition"] = condition
    for remote, local in {
        "temperature": "temperature",
        "feelsLikeTemperature": "feels_like",
        "minTemperature": "min_temperature",
        "maxTemperature": "max_temperature",
        "feelsLikeMinTemperature": "min_feels_like",
        "feelsLikeMaxTemperature": "max_feels_like",
        "heatIndex": "heat_index",
        "maxHeatIndex": "max_heat_index",
    }.items():
        temp = obj(data.get(remote))
        measured(local, temp.get("degrees"),
                 FAHRENHEIT if temp.get("unit") == "FAHRENHEIT" else CELSIUS, "temperature")
    for remote, local in {
        "relativeHumidity": "humidity_pct",
        "cloudCover": "cloud_cover_pct",
        "uvIndex": "uv_index",
        "thunderstormProbability": "thunderstorm_probability_pct",
    }.items():
        if (value := num(data.get(remote))) is not None:
            result[local] = value
    precip = obj(data.get("precipitation"))
    prob = obj(precip.get("probability"))
    if (value := num(prob.get("percent"))) is not None:
        result["precipitation_probability_pct"] = value
    if isinstance(value := prob.get("type"), str):
        result["precipitation_type"] = value
    for remote, local in (
        ("qpf", "rain_water_equivalent"),
        ("snowQpf", "snow_water_equivalent"),
    ):
        amount = obj(precip.get(remote))
        measured(local, amount.get("quantity"),
                 "in" if amount.get("unit") == "INCHES" else "mm", "precipitation")
    wind = obj(data.get("wind"))
    for remote, local in (("speed", "wind_speed"), ("gust", "wind_gust")):
        speed = obj(wind.get(remote))
        measured(local, speed.get("value"),
                 "mph" if speed.get("unit") == "MILES_PER_HOUR" else "km/h", "wind_speed")
    if (value := num(obj(wind.get("direction")).get("degrees"))) is not None:
        result["wind_direction_deg"] = value
    measured("pressure", obj(data.get("airPressure")).get("meanSeaLevelMillibars"), "hPa",
             "atmospheric_pressure")
    for remote, local in (("sunriseTime", "sunrise"), ("sunsetTime", "sunset")):
        if value := local_time(obj(data.get("sunEvents")).get(remote), zone):
            result[local] = value
    moon = obj(data.get("moonEvents"))
    if isinstance(value := moon.get("moonPhase"), str):
        result["moon_phase"] = value
    for remote, local in (("moonriseTimes", "moonrise"), ("moonsetTimes", "moonset")):
        if isinstance(values := moon.get(remote), list):
            result[local] = [stamp for value in values if (stamp := local_time(value, zone))]
    if not (set(result) - {"time", "source"}):
        raise AppError("Google Maps returned no weather measurements.", 502, code="no_results")
    return result


class GoogleMaps:
    """The shared provider client; each turn gets a separate bounded request counter."""

    def __init__(self, store):
        self.store = store
        self.slots = asyncio.Semaphore(3)

    def _post(self, method, body, sku):
        key = self.store.maps_key()
        if not key:
            raise AppError("Add a Google Maps API key in Settings → Providers.", 403)
        receipt = self.store.reserve_maps_call(sku)
        started = monotonic()
        status = "interrupted"
        try:
            if not hasattr(HTTP, "session"):
                HTTP.session = requests.Session()
                HTTP.session.trust_env = False
            with HTTP.session.post(
                BASE + method,
                json=body,
                headers={"X-Goog-Api-Key": key},
                timeout=(4, 10),
                allow_redirects=False,
                stream=True,
            ) as response:
                status = str(response.status_code)
                if response.status_code != 200:
                    message = {
                        400: "Google Maps rejected the requested inputs or time range.",
                        401: "Google Maps rejected the API key.",
                        403: "Google Maps denied access; check API key and project restrictions.",
                        429: "Google Maps reached a request quota.",
                    }.get(response.status_code, "Google Maps could not complete the request.")
                    raise AppError(message, 502, code="provider_error")
                content = bytearray()
                for chunk in response.iter_content(16_384):
                    content.extend(chunk)
                    if len(content) > MAX_RESPONSE_BYTES:
                        raise AppError("Google Maps returned too much data.", 502)
                data = json.loads(content)
                if not isinstance(data, dict):
                    raise ValueError("Invalid JSON object")
                return data
        except requests.Timeout as error:
            status = "timeout"
            raise AppError("Google Maps timed out.", 504, code="timeout") from error
        except (requests.RequestException, ValueError) as error:
            status = "transport_error"
            raise AppError(
                "Google Maps connection or response failed.", 502, code="provider_error"
            ) from error
        finally:
            # Attempts are a conservative estimate, including uncertain failures. No raw results,
            # key, query or coordinates enter the receipt or application log.
            self.store.settle_maps_call(receipt)
            LOGGER.info(
                "Maps %s %s %s elapsed_ms=%d", method, sku, status, (monotonic() - started) * 1000
            )

    async def call(self, method, body, sku="Maps Grounding Essentials"):
        await self.slots.acquire()
        worker = asyncio.create_task(asyncio.to_thread(self._post, method, body, sku))

        # Cancellation does not cancel requests already dispatched by a worker or release its
        # concurrency slot early. The worker settles the corresponding receipt regardless.
        def finished(task):
            self.slots.release()
            if not task.cancelled():
                task.exception()

        worker.add_done_callback(finished)
        return await asyncio.shield(worker)


class MapsTurn:
    def __init__(self, client, maximum):
        self.client, self.maximum, self.calls = client, maximum, 0
        self.deadline = None

    async def call(self, method, body, pro=False):
        if self.calls >= self.maximum:
            raise AppError(
                "The Maps request limit for this turn was reached.", 429, code="budget_exceeded"
            )
        self.calls += 1
        if self.deadline is None:
            self.deadline = monotonic() + TURN_TIMEOUT_SECONDS
        try:
            async with asyncio.timeout(max(0, self.deadline - monotonic())):
                return await self.client.call(
                    method, body, "Maps Grounding Pro" if pro else "Maps Grounding Essentials"
                )
        except TimeoutError as error:
            raise AppError(
                "The Maps lookup reached its time limit.", 504, code="timeout"
            ) from error

    async def places(self, args, home_location, units=METRIC):
        query, near, limit, extended, walking = args
        body = {"textQuery": query, "pageSize": limit, "includeExtendedDetails": extended}
        origin = waypoint(near, home_location) if near else None
        if origin:
            if coords := origin.get("latLng"):
                body["locationBias"] = {"circle": {"center": coords}}
            else:
                body["textQuery"] += " near " + origin["address"]
        if (
            near == HOME
            and home_location
            and (country := home_location.user_location.get("country"))
        ):
            body["regionCode"] = country
        if (
            walking is not None
            and near == HOME
            and "latLng" not in origin
            and not home_location.landmark
        ):
            raise AppError(
                "A walking limit needs a public landmark or exact home coordinates.",
                code="needs_location",
            )
        data = await self.call("searchText", body, pro=extended or limit > 5)
        places = data.get("places", [])
        summary = data.get("summary", "")
        if not isinstance(places, list) or not isinstance(summary, str):
            raise AppError("Google Maps returned an invalid place search.", 502)
        if len(places) > 10 or len(summary) > 24_000:
            raise AppError("Google Maps returned too much place data.", 502)

        length = "mi" if units.system == "us" else "m"

        async def walk(place):
            checked = {
                "status": "unverified",
                f"distance_{length}": None,
                "duration_s": None,
                "source": None,
            }
            place_id = place.get("id")
            if not isinstance(place_id, str) or not place_id:
                return checked
            try:
                route = await self.call(
                    "computeRoutes",
                    {"origin": origin, "destination": {"placeId": place_id}, "travelMode": "WALK"},
                )
                routes = route.get("routes", [])
                first = obj(routes[0]) if isinstance(routes, list) and routes else {}
                duration = first.get("duration")
                if isinstance(duration, str) and re.fullmatch(r"\d+(?:\.\d{1,9})?s", duration):
                    seconds = float(duration[:-1])
                    distance = first.get("distanceMeters")
                    if type(distance) is int and distance >= 0:
                        checked[f"distance_{length}"] = convert(distance, "m", length)
                    checked.update(
                        status="within_limit" if seconds <= walking * 60 else "outside_limit",
                        duration_s=seconds,
                        source=source(first.get("attribution")),
                    )
            except AppError:
                pass
            return checked

        places = [obj(place) for place in places]
        checks = (
            await asyncio.gather(*(walk(place) for place in places))
            if walking
            else [None] * len(places)
        )
        rows = [
            {
                "index": index,
                "maps_url": url(obj(place.get("googleMapsLinks")).get("placeUrl")),
                "source": source(place.get("attribution")),
                "reachability": checks[index],
            }
            for index, place in enumerate(places)
        ]
        warnings = []
        if walking:
            if near == HOME and "latLng" not in origin:
                warnings.append(
                    "Times start at the configured public landmark, not the exact home."
                )
            warnings.append(
                "Walking routes may have errors or missing pedestrian paths. Only recommend "
                "places as within the requested limit if reachability.status is within_limit. "
                "Indices correspond to the original Google summary; never infer walking times."
            )
        incomplete = any(check and check["status"] == "unverified" for check in checks)
        return result(
            "partial" if incomplete else "ok" if rows or summary else "no_results",
            {"summary": summary, "places": rows, "warnings": warnings},
        )

    async def weather(self, args, home_location, units=METRIC):
        location, times = args
        loc = waypoint(location, home_location)
        body = {"location": loc, "capabilities": ["WEATHER"], "unitsSystem": "METRIC"}
        now = datetime.now(UTC)
        zone = (
            timezone(home_location.user_location.get("timezone"))
            if location == HOME and home_location
            else None
        )
        current = None
        # Only relative dates require the location's timezone before making forecasts. Use a
        # current-conditions lookup for an explicit/unknown zone rather than the HA timezone.
        if any(type(day) is int for day, hour in times) and zone is None:
            current = await self.call("lookupWeather", body)
            zone = timezone(current.get("timeZone"))
            if zone is None:
                raise AppError(
                    "Google Maps did not resolve the location timezone; use an exact date.",
                    code="needs_location",
                )

        async def lookup(day, hour):
            row = {"requested": {"day": day, "hour": hour}, "error": None}
            request = dict(body)
            try:
                if day is not None:
                    civil = (
                        now.astimezone(zone).date() + timedelta(days=day)
                        if type(day) is int
                        else date.fromisoformat(day)
                    )
                    request["date"] = {"year": civil.year, "month": civil.month, "day": civil.day}
                    if hour is not None:
                        request["hour"] = hour
                data = (
                    current
                    if day is None and current is not None
                    else await self.call("lookupWeather", request)
                )
                observed_zone = timezone(data.get("timeZone")) or zone
                row["weather"] = weather_value(data, observed_zone, units)
                return row, observed_zone
            except AppError as error:
                row["error"] = str(error)
                return row, zone

        rows = await asyncio.gather(*(lookup(day, hour) for day, hour in times))
        successful = sum("weather" in row for row, _ in rows)
        effective_zone = next((tz for _, tz in rows if tz is not None), zone)
        return result(
            "ok" if successful == len(rows) else "partial" if successful else "provider_error",
            {
                "timezone": str(effective_zone) if effective_zone else None,
                "results": [row for row, _ in rows],
            },
        )
