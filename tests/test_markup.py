import asyncio
from unittest.mock import patch

import pytest
from bratan_ai.markup import CitationFilter, without_markup
from bratan_ai.provider import ModelResult, OpenAIProvider
from bratan_ai.speech import speech_text
from bratan_ai.store import Store
from bratan_ai.tools import TOOLS
from openai_prices import price

START, END, SEPARATOR = "\ue200", "\ue201", "\ue202"
LINK = "https://www.google.com/search?q=Weather+for+Manhattan%2C%20New%20York"
OTHER = "https://example.org/a_(b)?x=1;y=2"


@pytest.mark.parametrize(("text", "shown", "spoken"), [
    # Production, Dec 22: the speech model said the kind aloud and the chat showed "cite".
    (f"Частично солнечно. {START}cite{SEPARATOR}{LINK}{END}\n",
     f"Частично солнечно. ({LINK})\n", "Частично солнечно."),
    (f"Да. {START}cite{SEPARATOR}{LINK}{SEPARATOR}{OTHER}{END}",
     f"Да. ({LINK}, {OTHER})", "Да."),
    (f"Около 8 °C{START}cite{SEPARATOR}turn0search0{END}, ветер слабый.",
     "Около 8 °C, ветер слабый.", "Около 8 °C, ветер слабый."),
    (f"Около 8 °C{START}cite{SEPARATOR}{LINK}{END}, ветер слабый.",
     f"Около 8 °C ({LINK}), ветер слабый.", "Около 8 °C, ветер слабый."),
    # Never closed: whitespace or the end of the reply ends it.
    (f"Да. {START}cite{SEPARATOR}{LINK}", f"Да. ({LINK})", "Да."),
    (f"Да {START}cite{SEPARATOR}turn0 и ещё.", "Да  и ещё.", "Да  и ещё."),
    # Production, Dec 19: a stray end mark.
    (f"Нет, дождя не будет.{END}", "Нет, дождя не будет.", "Нет, дождя не будет."),
    (f"Это {START}entity{SEPARATOR}Тони{END} сегодня.", "Это Тони сегодня.", "Это Тони сегодня."),
    (f"{START}cite{SEPARATOR}{LINK}{END}", f"({LINK})", ""),
    # A start character before plain words is no markup.
    (f"Да {START}здесь.", "Да здесь.", "Да здесь."),
    # A citation without references, closed or cut off at the end of the reply.
    (f"Да. {START}cite{END}", "Да. ", "Да."),
    (f"Да. {START}cite", "Да. ", "Да."),
])
def test_citation_markup_becomes_a_link_list_or_nothing(text, shown, spoken):
    assert without_markup(text) == shown
    assert speech_text(text).strip() == spoken
    for size in (1, 2, 5):
        citations = CitationFilter()
        pieces = [citations.feed(text[start:start + size]) for start in range(0, len(text), size)]
        assert "".join(pieces) + citations.flush() == shown


def test_text_without_markup_streams_unchanged_and_at_once():
    text = "Включил свет вентилятора в спальне ([Google Maps](https://maps.google.com/?cid=1))."
    citations = CitationFilter()
    assert [citations.feed(char) for char in text] == list(text)
    assert citations.flush() == ""


def test_a_citation_is_held_only_until_it_ends():
    citations = CitationFilter()
    assert citations.feed("Частично солнечно. ") == "Частично солнечно. "
    assert citations.feed(START + "ci") == ""
    assert citations.feed("te" + SEPARATOR + LINK[:12]) == ""
    assert citations.feed(LINK[12:] + END + "\n") == f"({LINK})\n"
    assert citations.flush() == ""


def test_the_model_stream_and_its_result_carry_no_markup(tmp_path):
    store = Store(tmp_path)
    price(store)
    text = f"Частично солнечно. {START}cite{SEPARATOR}{LINK}{END}"

    def events(key, body):
        for start in range(0, len(text), 7):
            yield {"type": "response.output_text.delta", "delta": text[start:start + 7]}
        yield {"type": "response.completed", "response": {
            "model": "gpt-6-luna", "usage": {"input_tokens": 10, "output_tokens": 5},
            "output": [{"type": "message", "role": "assistant",
                        "content": [{"type": "output_text", "text": text}]}]}}

    async def scenario():
        model = OpenAIProvider(store)
        deltas, results = [], []
        with patch.dict("os.environ", {"OPENAI_API_KEY": "fixture"}), patch.object(
                model, "_events", events):
            async for item in model.stream([{"role": "user", "content": "x"}],
                                           definitions=TOOLS):
                (deltas if isinstance(item, str) else results).append(item)
        assert "".join(deltas) == f"Частично солнечно. ({LINK})"
        assert isinstance(results[-1], ModelResult)
        assert results[-1].output[0]["content"][0]["text"] == f"Частично солнечно. ({LINK})"

    asyncio.run(scenario())
