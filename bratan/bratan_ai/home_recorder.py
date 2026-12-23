"""Bounded reads of Home Assistant's recorder for history analysis."""

from .errors import AppError
from .units import in_unit


class Recorder:
    """HomeAssistant's statistics and raw history reads; only the analysis planner calls them,
    one at a time through the home's RecorderGate."""

    async def analysis_statistics(self, entities, start, end, metrics, *, resolution=None):
        """Only the analysis planner calls this, after admitting a bounded plan."""
        rows, metadata = [], []
        async with self.socket(timeout=8, maximum=2_000_000) as ws:
            metas = await self.call(ws, 1, "recorder/get_statistics_metadata",
                                    statistic_ids=[e.id for e in entities])
            if not isinstance(metas, list):
                raise AppError("Invalid Home Assistant statistics metadata.", 502)
            for number, entity in enumerate(entities, 2):
                meta = next((m for m in metas if m.get("statistic_id") == entity.id), None)
                if not meta:
                    raise AppError("Statistics are unavailable for " + entity.name
                                   + ". Raw history may still exist.", 404)
                if (set(metrics) & {"min", "max", "mean"}
                        and meta.get("mean_type", 1 if meta.get("has_mean") else 0) != 1):
                    raise AppError(
                        "This statistic does not preserve numeric extrema or arithmetic means.",
                        422)
                if "change" in metrics and not meta.get("has_sum"):
                    raise AppError("Use change only for a statistic with an accumulated sum.", 422)
                # Home Assistant converts its statistics itself, within their unit class.
                unit = (entity.unit if entity.shown_unit and meta.get("unit_class")
                        else meta.get("display_unit_of_measurement", entity.unit))
                metadata.append({"entity_id": entity.id, "unit": unit})
                fields = {"types": list(metrics)}
                if meta.get("unit_class") and unit is not None:
                    fields["units"] = {meta["unit_class"]: unit}
                if resolution:
                    fields.update(statistic_ids=[entity.id], start_time=start, end_time=end,
                                  period=resolution)
                    result = await self.call(
                        ws, number, "recorder/statistics_during_period", **fields)
                    points = result.get(entity.id, []) if isinstance(result, dict) else None
                    if not isinstance(points, list):
                        raise AppError("Invalid Home Assistant statistics series.", 502)
                    rows.extend({**point, "entity_id": entity.id} for point in points)
                else:
                    fields["statistic_id"] = entity.id
                    fields["fixed_period"] = {"end_time": end}
                    if start is not None:
                        fields["fixed_period"]["start_time"] = start
                    result = await self.call(
                        ws, number, "recorder/statistic_during_period", **fields)
                    if not isinstance(result, dict):
                        raise AppError("Invalid Home Assistant statistic.", 502)
                    rows.append({**result, "entity_id": entity.id})
        return {"rows": rows, "metadata": metadata}

    async def analysis_segments(self, entities, start, end):
        """The HA action applies SQL LIMIT 1001 per entity and rejects truncation."""
        if self._services and "get_history" not in self._services.get("recorder", {}):
            raise AppError("This Home Assistant version lacks bounded recorder.get_history.", 422)
        try:
            async with self.socket(timeout=8, maximum=2_000_000) as ws:
                result = await self.call(
                    ws, 1, "call_service", domain="recorder", service="get_history",
                    service_data={"entity_id": [e.id for e in entities], "start_time": start,
                                  "end_time": end, "allow_truncation": False},
                    return_response=True)
        except AppError as error:
            if getattr(error, "code", None) == "service_validation_error":
                raise AppError(
                    "The bounded raw-history request exceeded HA's record limit or was invalid. "
                    "Narrow the period; no partial history was used.", 413) from error
            raise
        body = result.get("response") if isinstance(result, dict) else None
        if (not isinstance(body, dict) or not isinstance(body.get("history"), dict)
                or body.get("truncated")):
            raise AppError("Home Assistant returned invalid or truncated raw history.", 502)
        if any(not isinstance(points, list) or len(points) > 1001
               for points in body["history"].values()):
            raise AppError("Home Assistant raw history exceeded the analysis limit.", 413)
        for entity in entities:
            for point in body["history"].get(entity.id, []) if entity.shown_unit else []:
                if isinstance(point.get("state"), str):
                    point["state"] = in_unit(point["state"], entity.shown_unit, entity.unit,
                                             entity.device_class)
        return body["history"]
