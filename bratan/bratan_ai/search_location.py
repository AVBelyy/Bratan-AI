"""Resolve the Home zone to public search labels and cache them across restarts."""

import asyncio
import logging
from contextlib import suppress
from dataclasses import dataclass
from time import monotonic

import requests

from .errors import AppError

PHOTON = "https://photon.komoot.io/reverse"
# The app log shows uvicorn.error and its children.
LOGGER = logging.getLogger("uvicorn.error").getChild("web_search")


@dataclass(frozen=True)
class SearchLocation:
    user_location: dict
    neighborhood: str = ""
    landmark: str = ""
    coordinates: tuple[float, float] | None = None

    def preview(self) -> dict:
        return {**self.user_location, "neighborhood": self.neighborhood, "landmark": self.landmark,
                "has_coordinates": self.coordinates is not None}


def reverse_geocode(latitude: float, longitude: float) -> dict:
    """Request a public street and its locality, discarding house numbers and raw responses."""
    try:
        response = requests.get(PHOTON, params={
            "lat": latitude, "lon": longitude, "layer": "street", "limit": 1, "lang": "en",
        }, headers={"User-Agent": "Bratan-AI (Home Assistant add-on)"},
            timeout=(2, 3), allow_redirects=False)
        with response:
            if response.status_code != 200:
                LOGGER.info("Search geocoding returned HTTP %s", response.status_code)
                return {}
            features = response.json()["features"]
            if not features:
                return {}
            properties = features[0]["properties"]
            properties["locality"] = properties.get("locality") or properties.get("district")
            fields = {"city": "city", "region": "state", "country": "countrycode",
                      "neighborhood": "locality", "landmark": "name"}
            place = {key: value.strip() for key, field in fields.items()
                     if isinstance(value := properties.get(field), str)
                     and value.isprintable() and 0 < len(value.strip()) <= 120}
            # OpenAI accepts only a two-letter ISO country code in a search location.
            country = place.pop("country", "").upper()
            if len(country) == 2 and country.isascii() and country.isalpha():
                place["country"] = country
            return place
    except (requests.RequestException, AttributeError, KeyError, TypeError, ValueError) as error:
        LOGGER.info("Search geocoding unavailable (%s)", type(error).__name__)
        return {}


class HomeSearchLocation:
    def __init__(self, home):
        self.home = home
        self.lock = asyncio.Lock()
        self.failed_key = None
        self.retry_at = 0.0

    @staticmethod
    def approximate(position):
        return tuple(round(value, 3) for value in position)

    def cached(self, store) -> SearchLocation | None:
        settings = store.settings()
        mode = settings["web_search_location"]
        if mode == "off":
            return None
        position = self.home.home_coordinates() if mode == "home" else None
        location_fields = ("city", "region", "country")
        if mode == "manual":
            fields = {key: value for key in location_fields
                      if (value := settings[f"web_search_{key}"])}
            return SearchLocation(fields, landmark=settings["web_search_landmark"])
        if not position:
            return None
        place = store.search_geocode(self.approximate(position))
        fields = {key: value for key in ("city", "region")
                  if (value := place.get(key) or settings[f"web_search_home_{key}"])}
        if country := place.get("country"):
            fields["country"] = country
        if country := self.home.home_country():
            fields.setdefault("country", country)
        if (timezone := self.home.clock_context()["timezone"]) != "UTC":
            fields["timezone"] = timezone
        return SearchLocation(fields, place.get("neighborhood", ""),
                              settings["web_search_home_landmark"] or place.get("landmark", ""),
                              position)

    async def resolve(self, store) -> SearchLocation | None:
        if store.settings()["web_search_location"] != "home":
            return self.cached(store)
        if not self.home.home_coordinates():
            with suppress(AppError):
                await self.home.refresh()
        async with self.lock:
            position = self.home.home_coordinates()
            if position and store.settings()["web_search_location"] == "home":
                rounded = self.approximate(position)
                if not store.search_geocode(rounded) and (
                    rounded != self.failed_key or monotonic() >= self.retry_at
                ):
                    if place := await asyncio.to_thread(reverse_geocode, *rounded):
                        store.save_search_geocode(rounded, place)
                        LOGGER.info("Search geocoding found %s", ", ".join(place))
                    else:
                        self.failed_key, self.retry_at = rounded, monotonic() + 300
        return self.cached(store)
