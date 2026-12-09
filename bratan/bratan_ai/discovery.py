"""Translate common home requests using live HA metadata and dashboard controls."""

import re
from dataclasses import dataclass, replace

from .home import Entity
from .resolver import AREA_WORDS, contains, normalize

ROOM_NAMES = {
    **AREA_WORDS,
    "bathroom": r"bathroom|restroom|туалет\w*|ванн\w*|сануз\w*",
    "main bathroom": r"(?:main|master|primary) bathroom|главн\w* ванн\w*",
    "bedroom": r"bedroom|спальн\w*",
}
AUXILIARY_LIGHT = r"\b(?:night ?light|chamber|status|indicator|display|backlight)\b"
ROOM_KIND = {
    "bedroom": r"bedroom|спальн\w*",
    "bathroom": r"bathroom|restroom|туалет\w*|ванн\w*|сануз\w*",
}
LIGHT = r"\b(?:light(?:s|ing)?|lamp\w*|свет|освещени\w*|ламп\w*)\b"
SHADE = r"\b(?:shades?|blinds?|curtains?|штор\w*|жалюзи)\b"
CAMERA = r"\b(?:camera\w*|камер\w*)\b"
FAN = r"\b(?:fans?|вентилятор\w*)\b"
ALL = r"\b(?:all|every|все|весь|всей|повсюду|везде)\b"
ON = r"\b(?:включи(?:ть|те)?|вруби|turn on|switch on|switch .+ on|turn .+ on)\b"
OFF = r"\b(?:выключи(?:ть|те)?|отключи(?:ть|те)?|turn off|switch off|switch .+ off|turn .+ off)\b"
CLOSE = r"\b(?:close|lower|закрой(?:те)?|закрыть|опусти(?:ть|те)?)\b"
OPEN = r"\b(?:open|raise|открой(?:те)?|открыть|подними|поднять)\b"
DIRECT = (
    r"^(?:(?:пожалуйста|братан|можешь|please|can you|could you) )*"
    r"(?:включи\w*|выключи\w*|отключи\w*|вруби|открой\w*|открыть|закрой\w*|закрыть|"
    r"опусти\w*|подними|поднять|turn|switch|close|open|lower|raise)\b"
)
CONTROL_WORDS = {"light": LIGHT, "cover": SHADE, "fan": FAN,
                 "switch": r"\b(?:switches?|выключател\w*|розетк\w*)\b",
                 "humidifier": r"\b(?:humidifiers?|увлажнител\w*)\b",
                 "climate": r"\b(?:thermostat\w*|air condition\w*|термостат\w*|кондиционер\w*)\b"}
CONTROL_EXCLUSIONS = {
    "light": r"\b(?:night\w*|ночник\w*|hue|цвет\w*|подсвет\w*|brightness|яркост\w*)\b",
    "cover": r"\b(?:percent|процент\w*|half|половин\w*|\d+)\b",
    "fan": r"\b(?:speed|скорост\w*|low|medium|high|\d+)\b",
}
CONTROL_TARGETS = ("on", "off", "open", "closed")
CONDITIONAL = (
    r"\b(?:if|unless|when|then|except|don t|do not|если|когда|потом|не|кроме|остальн\w*)\b"
)



@dataclass(frozen=True)
class HomeRequest:
    operation: str
    entities: tuple[Entity, ...]
    values: tuple[str, ...] = ()
    power: Entity | None = None
    needs_power: bool = False
    error: str = ""
    default_domain: str = ""
    default_value: str = ""


def room(query: str, aliases: dict[str, set[str]], *, whole=False) -> tuple[str, ...]:
    matches = re.fullmatch if whole else re.search
    exact = [alias for alias in aliases if matches(rf"\b{re.escape(alias)}\b", query)]
    if exact:
        return tuple(sorted(aliases[max(exact, key=len)]))
    for name, pattern in ROOM_NAMES.items():
        if name in aliases and matches(rf"\b(?:{pattern})\b", query):
            return tuple(sorted(aliases[name]))
    for kind, pattern in ROOM_KIND.items():
        if matches(rf"\b(?:{pattern})\b", query):
            matches = {area for name, areas in aliases.items() if contains(name, rf"\b{kind}\b") for area in areas}
            primary = [name for name in matches if contains(name, r"\b(?:main|master|primary)\b")]
            return tuple(sorted(primary or matches))
    return ()


def words(entity: Entity) -> str:
    return normalize(f"{entity.name} {entity.id} {entity.device}")


def general_lights(entities: list[Entity]) -> tuple[Entity, ...]:
    lights = [e for e in entities if e.domain == "light" and e.writable]
    room_lights = [e for e in lights if (e.area or e.dashboard) and not contains(words(e), AUXILIARY_LIGHT)]
    lights = room_lights or lights
    if not lights:
        return ()
    # Prefer a dashboard's room control over its individual lamps when HA provides one.
    # A separate fixture (for example a ceiling fan light) still participates in an all-home change.
    selected = []
    for e in lights:
        peers = [p for p in lights if p.area and p.area == e.area and p.integration == e.integration
                 and p.id != e.id]
        if any(e.id in peer.members or (peer.dashboard and not e.dashboard) for peer in peers):
            continue
        selected.append(e)
    return tuple(selected)


def batteries(entities: list[Entity], rooms: tuple[str, ...]) -> tuple[Entity, ...]:
    candidates = [e for e in entities if e.domain == "sensor"
                  and e.unit == "%" and (e.device_class == "battery" or contains(words(e), r"\bbattery\b"))]
    dashboard = [e for e in candidates if e.dashboard]
    if dashboard:
        candidates = dashboard
    elif home := [e for e in candidates if e.area and e.integration != "mobile_app"]:
        candidates = home
    return tuple(e for e in candidates if not rooms or normalize(e.area) in rooms)


def control_domain(entity: Entity):
    if not entity.writable or entity.domain == "camera":
        return ""
    if entity.domain == "switch" and contains(words(entity), CAMERA):
        return ""
    actions = dict(entity.actions)
    if {"on", "off"} <= actions.keys():
        return entity.domain
    if {"open", "closed"} <= actions.keys() and entity.device_class not in {"garage", "door", "gate"}:
        return entity.domain
    if ("select_option" in actions.values() and contains(words(entity), SHADE)
            and any(normalize(option) == "blackout" for option in entity.options)):
        return "cover"
    return ""


def control_value(entity: Entity, target: str):
    actions = dict(entity.actions)
    if target in actions:
        return target
    if control_domain(entity) == "cover" and target in {"open", "closed"}:
        acceptable = {"blackout"} if target == "closed" else {"off", "open"}
        return next((option for option in entity.options if normalize(option) in acceptable), "")
    return ""


def follow_up_target(query: str):
    text = normalize(query)
    command = re.sub(r"^(?:(?:теперь\w*|тогда|братан|ну|а|now|then|okay|ok|please) )+", "", text)
    command = re.sub(r"\b(?:пожалуйста|обратно|снова|again|back|it|them)\b", "", command)
    command = " ".join(command.split())
    for target, pattern in (("on", ON), ("off", OFF), ("closed", CLOSE), ("open", OPEN)):
        if re.fullmatch(pattern, command):
            return target
    return ""


def explicit_control_target(query):
    text = normalize(query)
    if not re.match(DIRECT, text) or contains(text, CONDITIONAL + r"|\b(?:и|and)\b"):
        return ""
    targets = [target for target, pattern in zip(CONTROL_TARGETS, (ON, OFF, OPEN, CLOSE), strict=True)
               if contains(text, pattern)]
    return targets[0] if len(targets) == 1 else ""


def window_covers(entities: list[Entity], closing: bool, query: str):
    modes = [(e, next(value for value in e.options if normalize(value) == "blackout"))
             for e in entities if e.domain == "select" and e.writable and e.dashboard
             and contains(words(e), SHADE) and any(normalize(value) == "blackout" for value in e.options)]
    if modes and not contains(query, r"\b(?:blackout|light filter|light filtering|светофильтр\w*)\b"):
        ent = tuple(e for e, _ in modes)
        if closing:
            return ent, tuple(value for _, value in modes)
        off = tuple(next((value for value in e.options if normalize(value) in {"off", "open"}), "") for e in ent)
        if all(off):
            return ent, off
    covers = [e for e in entities if e.domain == "cover" and e.writable
              and e.device_class not in {"garage", "door", "gate"}
              and (e.device_class in {"awning", "blind", "curtain", "shade", "shutter"}
                   or contains(words(e), SHADE + r"|\b(?:blackout|light filter)\b"))]
    patterned = [e for e in covers if contains(words(e), r"\blight filter(?:ing)?\b" if
                 contains(query, r"\b(?:light filter|light filtering|светофильтр\w*)\b") else r"\bblackout\b")]
    covers = tuple(patterned or covers)
    return covers, ("closed" if closing else "open",) * len(covers)


def camera_request(entities: list[Entity]) -> HomeRequest:
    cameras = [e for e in entities if e.domain == "camera"]
    visible = [e for e in cameras if e.dashboard]
    if len(visible) == 1:
        cameras = visible
    elif len(cameras) != 1:
        security = [e for e in cameras if e.area or any(
            switch.dashboard and set(switch.dashboard) & set(e.dashboard)
            for switch in entities if switch.domain == "switch")]
        cameras = security or cameras
    if len(cameras) != 1:
        return HomeRequest("camera", tuple(cameras), error="Choose a camera by name.")
    camera = cameras[0]
    controls = [e for e in entities if e.domain == "switch" and e.writable
                and not contains(words(e), r"\b(?:turn on|turn off|enable|disable|privacy|motion|led|indicator|sound)\b")
                and (contains(words(e), CAMERA) or (e.device and e.device == camera.device))]
    nearby = [e for e in controls if set(e.dashboard) & set(camera.dashboard)]
    same_device = [e for e in controls if e.device and e.device == camera.device]
    same_name = [e for e in controls if set(normalize(e.name).split()) <= set(words(camera).split())]
    controls = nearby or same_device or same_name
    power = controls[0] if len(controls) == 1 else None
    return HomeRequest("camera", (camera,), power=power,
                       needs_power=bool(power and power.state == "off"))


class DiscoveryProfile:
    """Compile predictable discovery once per inventory revision, without model calls."""

    def __init__(self, entities: list[Entity], *, areas=()):
        entity_areas = {e.area: e for e in entities if e.area}
        registered_areas = {row["name"]: tuple(row.get("aliases") or ()) for row in areas}
        area_labels = {name: entity.area_aliases for name, entity in entity_areas.items()}
        area_labels.update(registered_areas)
        self.rooms = {normalize(name): {"name": name, "aliases": aliases}
                      for name, aliases in area_labels.items() if normalize(name)}
        self.area_aliases = {}
        for name, data in self.rooms.items():
            for term in (name, *data["aliases"]):
                if alias := normalize(term):
                    self.area_aliases.setdefault(alias, set()).add(name)
        selected = []
        for entity in entities:
            if (entity.domain == "select" and not entity.area and contains(words(entity), SHADE)
                    and len(names := room(normalize(entity.name), self.area_aliases)) == 1):
                area = next((e for name, e in entity_areas.items() if normalize(name) == names[0]), None)
                if area:
                    entity = replace(entity, area=area.area, area_id=area.area_id, area_aliases=area.area_aliases)
            selected.append(entity)
        self.entities = entities = selected
        self.by_identity = {e.identity: e for e in entities}
        self.terms: dict[str, list[Entity]] = {}
        kinds: dict[str, set[str]] = {}
        for entity in entities:
            classes = kinds.setdefault(entity.domain, set())
            if entity.device_class:
                classes.add(entity.device_class)
            keywords = normalize(f"{entity.id} {entity.name} {entity.area} {entity.device} {entity.integration} "
                                 f"{entity.device_class} {' '.join(entity.aliases)} "
                                 f"{' '.join(entity.dashboard)}").split()
            for token in set(keywords):
                if len(token) > 2:
                    self.terms.setdefault(token, []).append(entity)
        self.entity_types = {kind: sorted(classes) for kind, classes in sorted(kinds.items())}
        self.areas = set(self.rooms)
        self.commands = {}
        grouped = {}
        for entity in entities:
            if kind := control_domain(entity):
                grouped.setdefault(kind, []).append(entity)
        self.domain_words = {
            kind: CONTROL_WORDS.get(kind, rf"\b{re.escape(normalize(kind))}(?:s|es)?\b")
            for kind in grouped
        }
        for area in sorted(self.areas | {""}):
            selected = [e for e in entities if not area or normalize(e.area) == area or (
                not e.area and f" {area} " in f" {words(e)} "
            )]
            current = {e.identity for e in selected}
            for kind, available in grouped.items():
                devices = [e for e in available if e.identity in current]
                if kind == "light":
                    devices = general_lights(devices)
                for target in ("on", "off", "open", "closed"):
                    pairs = [(e, value) for e in devices if (value := control_value(e, target))]
                    if pairs:
                        controls, values = zip(*pairs)
                        self.commands[area, kind, target] = HomeRequest("change", controls, values)
            if "cover" in grouped:
                for closing in (True, False):
                    for kind in ("", "blackout", "light filter"):
                        devices, values = window_covers(selected, closing, kind)
                        target = "closed" if closing else "open"
                        self.commands[area, "cover", target + (" " + kind if kind else "")] = (
                            HomeRequest("change", devices, values)
                        )
            self.commands[area, "camera", "view"] = camera_request(selected)
            self.commands[area, "battery", "read"] = HomeRequest("battery", batteries(entities, (area,) if area else ()))
            for kind in ("temperature", "humidity"):
                sensors = [e for e in selected if e.domain == "sensor" and e.device_class == kind]
                displayed = [e for e in sensors if e.dashboard]
                if displayed:
                    sensors = displayed
                if sensors and (not area or len(sensors) == 1):
                    self.commands[area, kind, "read"] = HomeRequest(kind, tuple(sensors))

    def control_types(self):
        result = {}
        for (_, kind, target), plan in self.commands.items():
            if target in CONTROL_TARGETS and plan.entities:
                result.setdefault(kind, set()).add(target)
        return {kind: sorted(targets) for kind, targets in sorted(result.items())}

    def room_action(self, area, kind, target, device_class=""):
        plan = self.commands.get((area, kind, target))
        if not plan or not device_class:
            return plan
        # A controller can represent a group of devices even when it has no device class of its own.
        affected = plan.entities
        if any(entity.domain != kind for entity in affected):
            affected = tuple(
                entity for entity in self.entities if normalize(entity.area) == area and entity.domain == kind
                and control_domain(entity) == kind and control_value(entity, target)
            )
        if affected and all(entity.device_class == device_class for entity in affected):
            return plan
        return None

    def export(self):
        return [
            {"area": area, "category": domain, "target": target, "entities": [e.identity for e in value.entities],
             **({"power": value.power.identity} if value.power else {})}
            for (area, domain, target), value in self.commands.items() if value.entities
        ]

    def model_hints(self, query):
        stop = {"the", "what", "can", "now", "how", "this", "any", "есть", "как", "где", "подскажи"}
        groups = [self.terms[token] for token in set(normalize(query).split()) - stop
                  if token in self.terms and len(self.terms[token]) < 100]
        weighted = {}
        for group in groups:
            for entity in group:
                count = 2 if entity.dashboard else 0
                if entity.domain == "sensor" and entity.unit == "%":
                    count += 1
                weighted[entity] = weighted.get(entity, 0) + count + 100 // len(group)
        ranked = sorted(weighted, key=lambda e: (-weighted[e], e.id))[:8]
        return ranked

    def resolve(self, query: str, defaults: dict[str, str] | None = None) -> HomeRequest | None:
        selected = self.match(query)
        if selected and selected.default_domain and defaults:
            item = self.by_identity.get(defaults.get(selected.default_domain))
            if item and item.writable and control_domain(item) == selected.default_domain:
                if value := control_value(item, selected.default_value):
                    selected = replace(selected, entities=(item,), values=(value,))
        return selected

    def clarify(self, domain: str, target: str, answer: str) -> HomeRequest | None:
        # Treat only a room or device name as a continuation of the earlier action.
        label = normalize(answer)
        label = re.sub(r"^(?:(?:в|во|на|in|the|моей|моем|мою|my) )+| (?:пожалуйста|please)$", "", label)
        areas = room(label, self.area_aliases, whole=True)
        if len(areas) == 1:
            return self.commands.get((areas[0], domain, target), HomeRequest("change", ()))
        matches = [e for e in self.entities if control_domain(e) == domain and
                   label in map(normalize, (e.name, e.id, *e.aliases))]
        if len(matches) == 1 and (value := control_value(matches[0], target)):
            return HomeRequest("change", (matches[0],), (value,))
        return None

    def clarification_choices(self, domain, target):
        for area, room_data in self.rooms.items():
            if (action := self.commands.get((area, domain, target))) and action.entities:
                yield room_data["name"], "room", action
        for entity in self.entities:
            if control_domain(entity) == domain and (value := control_value(entity, target)):
                label = f"{entity.name} ({entity.area})" if entity.area else entity.name
                yield label, "device", HomeRequest("change", (entity,), (value,))

    def match(self, query: str) -> HomeRequest | None:
        text = normalize(query)
        rooms = room(text, self.area_aliases)
        if len(rooms) > 1:
            return None
        area = rooms[0] if rooms else ""
        if contains(text, r"\b(?:batter(?:y|ies)|батаре\w*|батарей\w*|аккумулятор\w*)\b") and (
            contains(text, r"\b(?:charge|level|percent|how|status|заряд\w*|како\w*|сколько|состояни\w*)\b")
            or text in {"battery", "batteries", "батареи", "батарейки"}
        ):
            return self.commands[area, "battery", "read"]
        on, off, closing, opening = (contains(text, rule) for rule in (ON, OFF, CLOSE, OPEN))
        conditional = contains(text, CONDITIONAL)
        if contains(text, CAMERA) and contains(
            text, r"\b(?:see|show|view|look|what|видно|покажи|снимок|кадр|посмотри)\w*\b",
        ):
            named = [e for e in self.entities if e.domain == "camera" and
                     f" {normalize(e.name)} " in f" {text} " and normalize(e.name) != "camera"]
            if named:
                return camera_request([*named, *(e for e in self.entities if e.domain == "switch")])
            return self.commands[area, "camera", "view"]
        if conditional or (on and off) or (closing and opening):
            return None
        domains = [domain for domain, pattern in self.domain_words.items() if contains(text, pattern)]
        if len(domains) <= 1 and (verb := re.match(DIRECT, text)) and not contains(text, r"\b(?:и|and)\b"):
            domain = domains[0] if domains else ""
            target = "closed" if closing else "open" if opening else "on" if on else "off" if off else ""
            spelling = target
            if domain == "cover" and contains(text, r"\b(?:light filter(?:ing)?|светофильтр\w*)\b"):
                spelling += " light filter"
            elif domain == "cover" and contains(text, r"\bblackout\b"):
                spelling += " blackout"
            if target and domain and not contains(text, CONTROL_EXCLUSIONS.get(domain, r"(?!)")):
                if area:
                    return self.commands.get((area, domain, spelling))
                broad = self.commands.get(("", domain, spelling))
                if broad is None:
                    return None
                if contains(text, ALL):
                    return replace(broad, default_domain=domain, default_value=target) if spelling == target else broad
                description = re.sub(r"^(?:on |off )?(?:the )?|(?: please| пожалуйста)$", "", text[verb.end():].strip())
                if re.fullmatch(self.domain_words[domain], description):
                    if len(broad.entities) != 1:
                        broad = replace(broad, entities=(), values=())
                    return replace(broad, default_domain=domain, default_value=target)
            if target and not contains(text, ALL):
                named = [e for e in self.entities if e.writable and control_domain(e)
                         and (not area or normalize(e.area) == area)
                         and any(len(term) > 3 and f" {term} " in f" {text} "
                                 for term in map(normalize, (e.name, *e.aliases)))]
                if len(named) == 1 and (value := control_value(named[0], target)):
                    return HomeRequest("change", tuple(named), (value,))
        if not domains and contains(text, r"\b(?:current|now|сейчас|текущ\w*)\b") and not contains(
            text, r"\b(?:yesterday|history|hours?|вчера|истори\w*|график\w*|час\w*|был\w*)\b",
        ):
            measurements = [kind for kind, pattern in (
                ("temperature", r"\b(?:temperature|температур\w*)\b"),
                ("humidity", r"\b(?:humidity|влажност\w*)\b"),
            ) if contains(text, pattern)]
            if len(measurements) == 1 and (area or contains(text, r"\b(?:home|indoors|дома|доме|квартир\w*)\b")):
                return self.commands.get((area, measurements[0], "read"))
        return None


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
