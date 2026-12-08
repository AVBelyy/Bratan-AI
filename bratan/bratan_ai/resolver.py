"""Local bilingual matching for home measurements and contacts."""

import re
import unicodedata
from dataclasses import asdict, dataclass

PROMPTS = {
    "missing_intent": "Which device or measurement do you mean?",
    "no_match": "No eligible entity matched this request.",
    "ambiguous": "Choose the intended sensor or area.",
    "unavailable": "The identified sensor currently has no usable state.",
    "matched": "The selected entity is eligible for a read.",
}

AREA_WORDS = {
    "bedroom": r"bedroom|спальн\w*",
    "kitchen": r"kitchen|кухн\w*",
    "living room": r"living room|гостин\w*",
    "entrance": r"entrance|front door|входн\w*|прихож\w*",
    "main bathroom": r"main bathroom|главн\w* ванн\w*",
    "guest room": r"guest room|гостев\w* комнат\w*",
    "study": r"study|кабинет\w*",
}

RU_TO_LATIN = dict(zip(
    "абвгдежзийклмнопрстуфхцчшщъыьэюя",
    "a b v g d e zh z i y k l m n o p r s t u f kh ts ch sh shch _ y _ e yu ya".split(),
    strict=True,
))
RU_TRANSLATE = str.maketrans({letter: value.replace("_", "") for letter, value in RU_TO_LATIN.items()})

WEIGHT_WORDS = r"\b(?:weight|weigh\w*|вес\w*)\b"
PET_WORDS = r"\b(?:cat|cats|pet|кот(?:а|у|ом|ы)?|кошк\w*|питом\w*)\b"
BOX_WORDS = r"\b(?:litter (?:box|robot)|лот(?:ок|к\w*)|туалет\w*)\b"
TEMPERATURE_WORDS = r"\b(?:temperature|температур\w*|градус\w*)\b"
HUMIDITY_WORDS = r"\b(?:humidity|влажност\w*)\b"
DOOR_WORDS = r"\b(?:door|двер\w*)\b"
OPEN_WORDS = r"\b(?:open|closed|откры\w*|закры\w*)\b"
EQUIPMENT_WORDS = r"\b(?:printer|nozzle|drying|печат\w*|сопл\w*|сушил\w*)\b"


def normalize(text: str) -> str:
    normalized = unicodedata.normalize("NFKC", text).casefold().replace("ё", "е")
    return " ".join(re.findall(r"[^\W_]+", normalized))


def contains(text: str, expression: str) -> bool:
    return re.search(expression, text) is not None


@dataclass(frozen=True)
class Intent:
    measurement: str
    target: str = ""
    area: str = ""
    subject: str = ""


@dataclass(frozen=True)
class Candidate:
    entity_id: str
    role: str
    area: str
    device: str
    score: int
    reasons: tuple[str, ...]
    availability: str


def weight_role(entity: dict) -> str:
    if entity.get("integration") != "litterrobot" or entity.get("device_class") != "weight":
        return ""
    device = normalize(entity.get("device", ""))
    model = normalize(entity.get("model", ""))
    if contains(f"{device} {model}", r"\blitter robot\b"):
        return "litter_box_last_pet_weight"
    if contains(model, r"\b(?:cat|dog)\b"):
        return "pet_profile_weight"
    return ""


def parse_intent(query: str, entities: list[dict]) -> Intent | None:
    text = normalize(query)
    area_names = sorted({normalize(e.get("area", "")) for e in entities} - {""},
                        key=lambda name: (-len(name), name))
    area = next((name for name in area_names if f" {name} " in f" {text} "), "")
    area = area or next((name for name, aliases in AREA_WORDS.items() if contains(text, aliases)), "")
    if contains(text, WEIGHT_WORDS):
        latin = text.translate(RU_TRANSLATE)
        names = {normalize(entity.get("device", "")) for entity in entities
                 if weight_role(entity) == "pet_profile_weight"}
        pet = next((name for name in sorted(names, key=lambda x: (-len(x), x))
                    if name and f" {name} " in f" {latin} "), "")
        if contains(text, BOX_WORDS):
            return Intent("weight", "litter_box", area)
        if pet or contains(text, PET_WORDS):
            return Intent("weight", "pet", area, pet)
        return None

    if contains(text, TEMPERATURE_WORDS):
        if contains(text, EQUIPMENT_WORDS):
            return None
        return Intent("temperature", area=area)
    if contains(text, HUMIDITY_WORDS):
        return Intent("humidity", area=area)
    if contains(text, DOOR_WORDS) and contains(text, OPEN_WORDS):
        return Intent("door_open", area=area)
    return None


def candidate_for(entity: dict, intent: Intent) -> Candidate | None:
    entity_id = entity["entity_id"]
    device = entity.get("device", "")
    area = entity.get("area", "")
    physical_class = entity.get("device_class", "")
    role = physical_class
    area_matches = intent.area and normalize(area) == intent.area
    if intent.area and not area_matches:
        return None

    if intent.measurement == "weight":
        role = weight_role(entity)
        if intent.target == "litter_box" and role != "litter_box_last_pet_weight":
            return None
        if intent.target == "pet" and role not in {"pet_profile_weight", "litter_box_last_pet_weight"}:
            return None
        if intent.subject and (role != "pet_profile_weight" or normalize(device) != intent.subject):
            return None
        score, reasons = 60, ["Whisker integration and weight device class"]
        if role == "pet_profile_weight":
            score += 30
            reasons.append("Entity belongs to a pet-profile device")
        else:
            reasons.append("Entity reports the litter box's last pet measurement")
        if intent.subject:
            score += 35
            reasons.append("Pet profile name matches the query")
    elif intent.measurement == "door_open":
        if not entity_id.startswith("binary_sensor.") or physical_class not in {"door", "opening"}:
            return None
        role = "door_contact"
        score, reasons = 60, ["Binary contact sensor with door/opening device class"]
    else:
        if not entity_id.startswith("sensor.") or physical_class != intent.measurement:
            return None
        score, reasons = 60, [f"Matches HA {physical_class} device class"]
        if intent.measurement == "temperature":
            label = normalize(entity.get("label", ""))
            if entity.get("integration") == "bambu_lab" or contains(label, EQUIPMENT_WORDS):
                return None
            reasons.append("Eligible for an ambient-temperature query")

    if area_matches:
        score += 20
        reasons.append("Matches the requested HA area")

    return Candidate(entity_id, role, area, device, score, tuple(reasons), entity["availability"])


def resolve(query: str, entities: list[dict]) -> dict:
    intent = parse_intent(query, entities)
    ranked = sorted(
        (candidate for entity in entities
         if intent and (candidate := candidate_for(entity, intent))),
        key=lambda candidate: (-candidate.score, candidate.entity_id),
    )
    top = None
    if intent is None:
        status = "missing_intent"
    elif not ranked:
        status = "no_match"
    elif len(ranked) >= 2 and ranked[0].score == ranked[1].score:
        status = "ambiguous"
    else:
        top = ranked[0]
        status = "matched" if top.availability == "available" else "unavailable"

    result = {"query": query, "status": status, "message": PROMPTS[status],
              "candidates": [asdict(item) for item in ranked]}
    if intent:
        result["measurement"] = intent.measurement
        if intent.area:
            result["area"] = intent.area
        if intent.subject:
            result["subject"] = intent.subject
    if top:
        result["selected_entity_id"] = top.entity_id
        result["selected_role"] = top.role
        if intent and intent.target == "pet" and top.role == "litter_box_last_pet_weight":
            result["attribution"] = "litter_box_last_pet_only"
    return result
