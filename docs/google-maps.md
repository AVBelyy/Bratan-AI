# Google Maps tools

Bratan exposes `search_places` and `lookup_weather` when the administrator has saved a Google
Maps API key, verified the text LLM's data handling, and enabled the tools. The key uses the
same encrypted credential store as other providers. Google REST endpoints are fixed in the
adapter (`mapstools.googleapis.com/v1:searchText`, `:computeRoutes`, `:lookupWeather`); OAuth,
Gemini and separate Places/Weather API keys are not required.

Create a Google Cloud project with billing enabled, enable **Maps Experience agent tools**
(`mapstools.googleapis.com`), and restrict a dedicated API key to that API. Save it under
**Settings → Providers → Google Maps**. For test-only use Google also offers a Maps Demo Key.

- `$home` resolves through the existing **Settings → Location** configuration. Explicit public
  places do not attach the default location. Manual location without an exact landmark cannot
  establish a home walking limit. The model may rephrase, translate and correct spelling in
  search queries and place names, preserving criteria such as closest and open now. Origins
  and hard walking limits belong in separate arguments. Privacy is enforced by model
  instructions rather than a word-matching filter: the model must not include private home
  data in free-text queries, and no private-context override is exposed for Maps.
- A walking limit verifies each candidate with `computeRoutes` in parallel; missing, failed or
  over-budget routes are unverified. The original summary indices and source links stay paired.
- Weather selects only `WEATHER`, in metric units; multiple dates/hours run in parallel. A
  current-conditions lookup resolves the target timezone when an explicit place is queried for
  a relative day. Current data from that lookup is reused if also requested. No weather history
  is substituted for out-of-range requests. Empty or failed results are not invented.
- Each turn has a configurable total request allowance (default 25, including an optional timezone lookup) and a 15-second lookup
  deadline; the adapter shares three HTTP worker slots. It never automatically retries a billed
  request. Requests wait for voice-turn confirmation and are charged to the current turn.

## Data handling and activation

Google requires the selected LLM not to cache, store or improve itself using Maps Content
([official setup and requirements](https://developers.google.com/maps/ai/maps-experience-agent-tools),
[service terms](https://cloud.google.com/maps-platform/terms/maps-service-terms)). Bratan does
not persist raw Maps responses, coordinates, content tokens or routing tokens in its journal,
debug traces or cache; source links accompany the model's grounded answer. Debug tool results
retain local validation/provider errors, attempted request counts, timings and aggregate
result diagnostics (candidate count, walking-check outcomes, weather lookup counts), not
Google summaries, URLs, distances, durations or weather measurements. The model is instructed
not to forward raw Maps Content to other search services; follow-on web search input and
output diagnostics are omitted to avoid persisting model-generated copies of Maps data. It uses explicit
prefix caching before tool output only and rejects implicit-cache fallback for a request
containing Maps data. The administrator must verify the LLM provider's own retention and
cache behavior before enabling **LLM data handling verified**. `store: false` alone is not
sufficient to establish this. The setting is off by default and resets on changing text models.
Do not enable it solely because a Google key is configured. A Google-only integration test
can run without any LLM or HA connection.

## Cost estimates

Google's pay-as-you-go monthly allowances are separate for Maps Grounding Essentials (10,000)
and Pro (5,000). Bratan counts requests locally, including uncertain failures, using midnight
Pacific on the first of the month to reset the counters; amounts beyond the local allowances
use the published first paid-tier rates. These are estimates, not Google invoices: calls from
other projects on the billing account and pricing changes are not visible to this adapter.
Reservations and usage receipts share Bratan's existing spending caps; there is no automatic
retry or unbounded fan-out. Use Google Cloud billing/quotas independently to enforce account
limits.

## Experimental smoke test

Run from the repository using a dedicated key file and an environment with direct network
access to Google:

```sh
.venv/bin/python scripts/check_google_maps.py --key-file /path/to/experimental.key
```

The script makes at most five Essentials requests for public locations, verifies the adapter's
place search, walking and weather normalization, prints timings and counts, and never sends
data to an LLM or changes the production instance. A temporary local vault and database are
removed when the script exits. No key or raw Maps results are printed.
