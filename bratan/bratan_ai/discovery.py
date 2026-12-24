"""Registry and dashboard metadata. The model resolves language and selects targets."""

from .controls import control_domain


class DiscoveryProfile:
    def __init__(self, entities, *, areas=()):
        self.entities = entities
        self.catalog = None  # What context.catalog_text() made of it, and for what.
        self.rooms = {
            row["name"]: {"name": row["name"], "aliases": tuple(row.get("aliases") or ())}
            for row in areas
        }
        for entity in entities:
            if entity.area:
                self.rooms.setdefault(
                    entity.area, {"name": entity.area, "aliases": entity.area_aliases}
                )

    def export(self):
        from .controls import capabilities

        return [
            {
                "area": entity.area,
                "category": entity.domain,
                "actions": capabilities(entity),
                "entities": [entity.identity],
            }
            for entity in self.entities
            if control_domain(entity)
        ]


def dashboard_entities(config: dict, path: str) -> dict[str, set[str]]:
    """Index entities rendered by a dashboard, excluding conditions and action targets."""
    indexed: dict[str, set[str]] = {}

    def visit(node, view):
        if isinstance(node, list):
            for child in node:
                visit(child, view)
        elif isinstance(node, dict):
            for key in ("entity", "camera_entity"):
                if isinstance(value := node.get(key), str):
                    indexed.setdefault(value, set()).add(view)
            for key in ("cards", "card", "sections", "elements", "entities", "badges", "header"):
                visit(node.get(key), view)
        elif isinstance(node, str):
            indexed.setdefault(node, set()).add(view)

    for index, view in enumerate(config.get("views", [])):
        if isinstance(view, dict):
            visit(view, f"{path}/{view.get('path') or index}")
    return indexed
