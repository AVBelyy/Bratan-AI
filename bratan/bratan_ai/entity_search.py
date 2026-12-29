"""Word search over entity metadata for find_entities, without language rules or translation.

A query matches the words of an entity's metadata as the catalog spells them. Words match
when they are equal, when one starts the other (a three-letter word only a word at most two
characters longer), or when they share a stem of at least four characters and each differs
from it by at most three final characters, so plural and inflected forms find each other.
Entities rank by the words they match: rare words weigh more than words many entities share,
and a word in the entity's own name, aliases, note, type or device class weighs twice a word
found only in its room, device, hub, model, integration, dashboards or entity ID.
"""

import math
import re
from functools import lru_cache

WORD = re.compile(r"[^\W_]+")
QUERY_WORDS = 24


@lru_cache(maxsize=4096)  # Entities keep their metadata between searches.
def words(*texts: str) -> frozenset[str]:
    return frozenset(WORD.findall(" ".join(texts).casefold()))


def own_words(entity) -> frozenset[str]:
    return words(entity.name, *entity.aliases, entity.note, entity.domain, entity.device_class)


def context_words(entity) -> frozenset[str]:
    return words(entity.id, entity.area, *entity.area_aliases, entity.device, entity.via,
                 entity.model, entity.integration, *entity.dashboard)


def same_word(query: str, word: str) -> bool:
    if query == word:
        return True
    short, long = sorted((query, word), key=len)
    if long.startswith(short) and (len(short) >= 4 or len(short) == 3 and len(long) <= 5):
        return True
    stem = next((i for i, (a, b) in enumerate(zip(query, word, strict=False)) if a != b),
                len(short))
    return stem >= 4 and len(query) - stem <= 3 and len(word) - stem <= 3


def query_terms(query: str) -> list[str]:
    """The query's distinct words; a single letter is not a word to search for, a digit is."""
    found = [term for term in re.findall(WORD, query.casefold()) if len(term) > 1 or term.isdigit()]
    return list(dict.fromkeys(found))[:QUERY_WORDS]


def rank(candidates: list, catalog: list, query: str) -> tuple[str | None, list]:
    """How the query matched, and the candidates it selects in order, each with the query words
    it matched. None: no query; "all": the first one matched every word; "some": ranked by the
    words they matched; "none": no candidate has a query word, so all of them are returned."""
    terms = query_terms(query)
    if not terms:
        return None, [(entity, []) for entity in candidates]
    entities = {entity.id: entity for entity in (*catalog, *candidates)}
    # Each distinct word is compared with the query once, however many entities have it.
    own, rest = {}, {}
    for key, entity in entities.items():
        for word in own_words(entity):
            own.setdefault(word, set()).add(key)
        for word in context_words(entity):
            rest.setdefault(word, set()).add(key)
    vocabulary = own.keys() | rest.keys()
    found = {}
    for term in terms:
        same = [word for word in vocabulary if same_word(term, word)]
        found[term] = (set().union(*(own.get(word, ()) for word in same)),
                       set().union(*(rest.get(word, ()) for word in same)))
    weight = {term: math.log((len(catalog) + 1) / (0.5 + sum(
        entity.id in named or entity.id in near for entity in catalog)))
        for term, (named, near) in found.items()}
    scored = []
    for entity in candidates:
        score, hits = 0.0, []
        for term, (named, near) in found.items():
            if entity.id in named:
                score += weight[term]
            elif entity.id in near:
                score += weight[term] / 2
            else:
                continue
            hits.append(term)
        if hits:
            scored.append((score, entity, hits))
    if not scored:
        return "none", [(entity, []) for entity in candidates]
    scored.sort(key=lambda row: (-row[0], -len(row[2])))
    how = "all" if len(scored[0][2]) == len(terms) else "some"
    return how, [(entity, hits) for _, entity, hits in scored]
