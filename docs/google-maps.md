# Google Maps

With a Google Maps API key, Bratan can find places, check how long the walk is, and look up the
weather. Without one, it searches the web instead.

## Set up

1. In a Google Cloud project with billing, enable **Maps Experience agent tools**
   (`mapstools.googleapis.com`) and create an API key restricted to it.
2. Save the key in **Settings → Providers → Google Maps**.
3. Google forbids the language model to cache, store or learn from Maps content ([Google's
   requirements](https://developers.google.com/maps/ai/maps-experience-agent-tools),
   [terms](https://cloud.google.com/maps-platform/terms/maps-service-terms)). Check that your
   OpenAI account's data settings meet this: Bratan's `store: false` is not enough. Then turn on
   **LLM data handling verified**. Changing the text model turns it off again.

Searches near home use the place set in **Settings → Location and units**. A walking limit from
home needs the home zone, or a manual location with a landmark.

## What it does

- `search_places` finds places. With a walking limit, it checks the route to each one, and Bratan
  is told to recommend only those it could confirm.
- `lookup_weather` gets the current weather or a daily or hourly forecast. It has no history, and
  a failed lookup is reported, not made up.

Each tool runs once per turn, within 15 seconds and **Maximum requests per turn** (25 by default)
for both. A failed request is never repeated. In a voice turn, requests wait until the turn is
confirmed.

## Privacy

Google gets the search and, for searches near home, the location you set. The model is told to keep
other private details out of its searches; this is an instruction, not a filter.

Bratan doesn't save what Google returns, not even in debug traces: they show only counts, timings
and errors. The answer itself, with its links, stays in the chat.

## Cost

Google gives 10,000 Essentials and 5,000 Pro requests a month for free, then charges about $7 and
$14 per 1,000. A search is Pro when it asks for more than five places or extra details. Bratan counts
its own requests, failed ones too, and adds the estimate to your spending limits. It can't see
other projects on the same billing account, so set a quota at Google as well.

## Test a key

```sh
.venv/bin/python scripts/check_google_maps.py --key-file /path/to/experimental.key
```

This makes at most five Essentials requests about public places, without a model or Home Assistant.
