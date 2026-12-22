"""Citation markup that a model sometimes writes into its reply text.

The model can mark a citation with private-use characters: U+E200, a kind such as "cite", U+E202
before each reference, then U+E201. No reader can see them, and a speech model says the kind
aloud. A citation becomes the usual parenthesized list of its links, so the transcript keeps
them and speech leaves them out like any other link list; references without a link are
dropped. Markup of another kind keeps its parts, without its kind.
"""

import re

START, END, SEPARATOR = "\ue200", "\ue201", "\ue202"
MARKUP = re.compile("[\ue200-\ue20f]")
LINK = re.compile(r"https?://\S+", re.I)


def rendered(block: str) -> str:
    kind, *parts = MARKUP.sub(SEPARATOR, block).split(SEPARATOR)
    parts = [part.strip() for part in parts if part.strip()]
    if kind.strip().endswith("cite"):
        links = [part for part in parts if LINK.fullmatch(part)]
        return f"({', '.join(links)})" if links else ""
    if not parts:
        return kind.strip()  # Not markup after all: a start character before plain words.
    return " ".join(parts)


class CitationFilter:
    """Streamed text with the markup replaced. Only a citation is held back, and only until it
    ends: a citation holds no whitespace, so whitespace ends one that was never closed."""

    def __init__(self):
        self.block: str | None = None
        self.spaced = True  # Whether the text so far ends with whitespace.

    def feed(self, text: str) -> str:
        out = []
        while text:
            if self.block is None:
                start = text.find(START)
                if start < 0:
                    out.append(self.text(text))
                    break
                out.append(self.text(text[:start]))
                self.block, text = "", text[start + 1:]
                continue
            end = next((index for index, char in enumerate(text)
                        if char == END or char.isspace()), None)
            if end is None:
                self.block += text
                break
            self.block += text[:end]
            out.append(self.citation())
            text = text[end + 1:] if text[end] == END else text[end:]
        return "".join(out)

    def text(self, text: str) -> str:
        text = MARKUP.sub("", text)
        if text:
            self.spaced = text[-1].isspace()
        return text

    def citation(self) -> str:
        text, self.block = rendered(self.block), None
        return self.text(text if self.spaced or not text else " " + text)

    def flush(self) -> str:
        return "" if self.block is None else self.citation()


def without_markup(text: str) -> str:
    citations = CitationFilter()
    return citations.feed(text) + citations.flush()
