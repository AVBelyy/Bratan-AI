"""Word search over entity metadata for find_entities, without language rules or translation.

A query matches the words of an entity's metadata as the catalog spells them. Words match
when they are equal, when one starts the other (a three-letter word only a word at most two
characters longer), or when they share a stem of at least four characters and each differs
from it by at most three final characters, so plural and inflected forms find each other.
Entities rank by the words they match: rare words weigh more than words many entities share,
and a word in the entity's own name, aliases, note, type or device class weighs twice a word
found only in its room, device, model, integration, dashboards or entity ID.
"""

import math
import re

WORD = re.compile(r"[^\W_]+")
QUERY_WORDS = 24


def words(*texts: str) -> frozenset[str]:
    return frozenset(WORD.findall(" ".join(texts).casefold()))


def own_words(entity) -> frozenset[str]:
    return words(entity.name, *entity.aliases, entity.note, entity.domain, entity.device_class)


def context_words(entity) -> frozenset[str]:
    return words(entity.id, entity.area, *entity.area_aliases, entity.device, entity.model,
                 entity.integration, *entity.dashboard)


def same_word(query: str, word: str) -> bool:
    if query == word:
        return True
    short, long = sorted((query, word), key=len)
    if long.startswith(short) and (len(short) >= 4 or len(short) == 3 and len(long) <= 5):
        return True
    stem = next((i for i, (a, b) in enumerate(zip(query, word, strict=False)) if a != b),
                len(short))
    return stem >= 4 and len(query) - stem <= 3 and len(word) - stem <= 3


def matched(query: str, vocabulary: frozenset[str]) -> bool:
    return any(same_word(query, word) for word in vocabulary)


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
    vocabulary = {entity.id: (own_words(entity), context_words(entity))
                  for entity in (*catalog, *candidates)}
    weight = {}
    for term in terms:
        found = sum(matched(term, own) or matched(term, rest)
                    for own, rest in (vocabulary[entity.id] for entity in catalog))
        weight[term] = math.log((len(catalog) + 1) / (found + 0.5))
    scored = []
    for entity in candidates:
        own, rest = vocabulary[entity.id]
        score, hits = 0.0, []
        for term in terms:
            if matched(term, own):
                score += weight[term]
            elif matched(term, rest):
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
