"use strict";

// A turn's debug trace as chat bubbles, in the order things happened: what was heard (STT), what
// the Text LLM was given, the steps it took, what it returned and how the reply was spoken (TTS).
// A bubble says one line and opens to its JSON. The raw events are in a side sheet.
const BratanTrace = (() => {
  const { node, parse, around, jsonBlock, copyText } = BratanDebug;
  const ICONS = {  // Material Symbols, on a 24 by 24 grid.
    look: "M15.5 14h-.79l-.28-.27A6.471 6.471 0 0 0 16 9.5 6.5 6.5 0 1 0 9.5 16c1.61 0 3.09-.59 4.23-1.57l.27.28v.79l5 4.99L20.49 19l-4.99-5zm-6 0C7.01 14 5 11.99 5 9.5S7.01 5 9.5 5 14 7.01 14 9.5 11.99 14 9.5 14z",
    act: "M11 21h-1l1-7H7.5c-.58 0-.57-.32-.38-.66.19-.34.05-.08.07-.12C8.48 10.94 10.42 7.54 13 3h1l-1 7h3.5c.49 0 .56.33.47.51l-.07.15C12.96 17.55 11 21 11 21z",
    note: "M11 7h2v2h-2zm0 4h2v6h-2zm1-9C6.48 2 2 6.48 2 12s4.48 10 10 10 10-4.48 10-10S17.52 2 12 2zm0 18c-4.41 0-8-3.59-8-8s3.59-8 8-8 8 3.59 8 8-3.59 8-8 8z",
    attention: "M1 21h22L12 2 1 21zm12-3h-2v-2h2v2zm0-4h-2v-4h2v4z",
    choose: "M4.25 5.61C6.27 8.2 10 13 10 13v6c0 .55.45 1 1 1h2c.55 0 1-.45 1-1v-6s3.72-4.8 5.74-7.39c.51-.66.04-1.61-.79-1.61H5.04c-.83 0-1.3.95-.79 1.61z",
    heard: "M12 14c1.66 0 2.99-1.34 2.99-3L15 5c0-1.66-1.34-3-3-3S9 3.34 9 5v6c0 1.66 1.34 3 3 3zm5.3-3c0 3-2.54 5.1-5.3 5.1S6.7 14 6.7 11H5c0 3.41 2.72 6.23 6 6.72V21h2v-3.28c3.28-.48 6-3.3 6-6.72h-1.7z",
    model: "M19 9l1.25-2.75L23 5l-2.75-1.25L19 1l-1.25 2.75L15 5l2.75 1.25L19 9zm-7.5.5L9 4 6.5 9.5 1 12l5.5 2.5L9 20l2.5-5.5L17 12l-5.5-2.5zM19 15l-1.25 2.75L15 19l2.75 1.25L19 23l1.25-2.75L23 19l-2.75-1.25L19 15z",
    said: "M3 9v6h4l5 5V4L7 9H3zm13.5 3c0-1.77-1.02-3.29-2.5-4.03v8.05c1.48-.73 2.5-2.25 2.5-4.02zM14 3.23v2.06c2.89.86 5 3.54 5 6.71s-2.11 5.85-5 6.71v2.06c4.01-.91 7-4.49 7-8.77s-2.99-7.86-7-8.77z",
    copy: "M16 1H4c-1.1 0-2 .9-2 2v14h2V3h12V1zm3 4H8c-1.1 0-2 .9-2 2v14c0 1.1.9 2 2 2h11c1.1 0 2-.9 2-2V7c0-1.1-.9-2-2-2zm0 16H8V7h11v14z",
    done: "M9 16.17 4.83 12l-1.42 1.41L9 19 21 7l-1.41-1.41z",
    close: "M19 6.41 17.59 5 12 10.59 6.41 5 5 6.41 10.59 12 5 17.59 6.41 19 12 13.41 17.59 19 19 17.59 13.41 12z",
  };
  const WRITES = /^(control|create|update|propose|request)_/;  // The tools that change something.
  const GOOD = ["verified", "already_set", "moving", "sent", "in_progress"];
  const BAD = /^(needs_|invalid|unsupported|blocked|uncertain|unknown|unavailable|insufficient|failed|error)/;
  const HEARD = /^(stt|speech|speculations|cancelled|upload|tentative|confirmed)/;  // The timing's fields about STT.
  const TROUBLE = / → |fail|no transcript|not connected|paused/;  // In a speech route: more than one plain attempt.
  const NOTHING = { text: "no result", attention: true };
  // Shown only among the raw events: they repeat what the bubbles already say.
  const QUIET = /^(Agent context|OpenAI |Live |Consent check|Public web search input|Google Maps lookup)/;

  function setIcon(target, name) {
    target.innerHTML = '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="' + ICONS[name] + '"/></svg>';
  }

  function iconButton(name, label, action) {
    const button = node("button", "icon-button");
    button.type = "button";
    button.title = label;
    button.setAttribute("aria-label", label);
    setIcon(button, name);
    button.addEventListener("click", () => action(button));
    return button;
  }

  const plain = (text) => text.replaceAll("_", " ");
  const words = (name) => name[0].toUpperCase() + plain(name.slice(1));
  const seconds = (ms) => (ms / 1000).toFixed(1) + " s";
  const count = (number, word) => number + " " + word + (number === 1 ? "" : "s");
  const joined = (...parts) => parts.filter(Boolean).join(" · ");
  const short = (number, thousand) => number < 1000 ? String(number) :
    (number / 1000).toFixed(number < 10000 ? 1 : 0) + thousand;
  const isId = (text) => /^[0-9a-f]{16,}$|_[0-9a-f]{12,}$/.test(text);

  function size(text) {
    const bytes = new TextEncoder().encode(text).length;
    return bytes < 1000 ? bytes + " B" : short(bytes, " KB");
  }

  // A longer text on one line. Data inside a text is only measured: its place is in the JSON.
  const excerpt = (text) => /^\s*[\[{]/.test(text) ? "text, " + size(text) :
    text.replace(/\[([^\]]*)\]\([^)]*\)/g, "$1").replace(/\*\*|`/g, "").replace(/\s+/g, " ").trim().slice(0, 300);

  function part(title, value) {
    const box = node("div"), head = node("div", "trace-part");
    head.append(node("span", "", title), iconButton("copy", "Copy JSON", async (button) => {
      try {
        await copyText(JSON.stringify(value, null, 2), head);
        setIcon(button, "done");
        setTimeout(() => setIcon(button, "copy"), 1500);
      } catch { setIcon(button, "attention"); }
    }));
    box.append(head, jsonBlock(value));
    return box;
  }

  // One piece of a model's input: whose it is, how it begins and how much it is. A tap shows it.
  function entry(name, value, beginning) {
    const box = node("details", "trace-item"), summary = node("summary");
    const text = typeof value === "string" ? value :
      Array.isArray(value) && value.every((item) => typeof item?.text === "string") ?
        value.map((item) => item.text).join("\n") : undefined;
    const start = beginning ?? (text ? text.replace(/\s+/g, " ").trim().slice(0, 160) :
      Array.isArray(value) ? value.map((item) => item.name ?? item.type).join(", ") : describe(value, new Map()));
    summary.append(node("b", "", name), node("span", "", start), node("span", "", size(text ?? JSON.stringify(value))));
    box.append(summary);
    box.addEventListener("toggle", () => {
      if (!box.open || box.children.length > 1) return;
      const [before, data, after] = text === undefined ? ["", value] : around(text);
      if (!data) return box.append(node("pre", "", text));
      if (before) box.append(node("p", "", before));
      box.append(jsonBlock(data));
      if (after) box.append(node("p", "", after));
    });
    return box;
  }

  function given({ input, tools = [], ...settings }) {
    const names = { function_call: "Call", function_call_output: "Result", reasoning: "Reasoning" };
    return [...input.map((item) => entry(names[item.type] ?? words(item.role ?? item.type ?? "item"),
      item.content ?? item.output ?? item)), entry("Tools", tools), entry("Settings", settings)];
  }

  // What the model that selects the prompt was given: the request, the lists it chooses from, and
  // the questions that it answers with yes or no.
  function selected({ state, questions }) {
    const all = Object.entries(questions), lists = all.filter(([, item]) => item.criteria);
    const others = all.filter(([, item]) => !item.criteria).map(([, item]) => item.instructions);
    return [entry("Message", state.message), ...(state.before ? [entry("Before", state.before.join("\n"))] : []),
      ...lists.map(([id, item]) => entry(words(id.replace(/\d+$/, "")), item, Object.keys(item.criteria).join(", "))),
      entry("Questions", others, others.join(" "))];
  }

  // What was asked, without keys, empty values and flags: "Living blackout, Study blackout · open".
  function describe(value, names, key = "") {
    if (Array.isArray(value)) {
      const items = value.map((item) => describe(item, names)).filter(Boolean);
      return items.join(value.some((item) => item && typeof item === "object") ? "; " : ", ");
    }
    if (value && typeof value === "object") {
      return joined(...Object.entries(value).map(([name, item]) => describe(item, names, name)));
    }
    if (typeof value === "number") return !key || key === "value" ? String(value) : value ? plain(key) + " " + value : "";
    if (typeof value !== "string" || !value) return "";
    return names.get(value) ?? (isId(value) ? "" :
      excerpt(plain(value)).replace(/(\d{4}-\d\d-\d\d)T(\d\d:\d\d)\S*/g, "$1 $2"));
  }

  const reading = (item) => [item.name, item.state, item.unit]
    .filter((part) => part !== undefined && part !== null && part !== "").join(" ");

  // What came back: a failure and its reason, the outcomes of changes, readings, or what was found.
  function outcome(value, args) {
    if (typeof value === "string") return { text: excerpt(value) };
    if (!value || typeof value !== "object") return { text: String(value) };
    const status = String(value.status ?? value.outcome ?? "");
    if (value.error || BAD.test(status)) {
      return { attention: true, text: [BAD.test(status) ? plain(status) : "", value.error ?? value.reason ?? value.instruction]
        .filter(Boolean).join(": ") };
    }
    const answer = value.answer ?? value.text;
    if (typeof answer === "string") return { text: excerpt(answer) };
    if (value.state !== undefined) return { text: reading(value), names: [value.name] };
    const lists = Object.entries(value).filter(([key, item]) => Array.isArray(item) && !(key in Object(args)));
    const [key, list] = lists.findLast(([, items]) => items.length) ?? lists.at(-1) ?? [];
    if (list) return found(plain(key), list, Math.max(value.total ?? 0, value.row_count ?? 0, list.length));
    const asked = describe(args, new Map());
    const facts = Object.entries(value).filter(([name, item]) => typeof item === "string" &&
      !["status", "outcome"].includes(name) && !isId(item) && !/^\[omitted|^\d{4}-\d\d-\d\dT/.test(item) &&
      !asked.includes(plain(item))).map(([, item]) => excerpt(item));
    const times = Object.entries(value).filter(([name, item]) => name.endsWith("_ms") && item >= 100)
      .map(([name, item]) => plain(name.slice(0, -3)) + " " + seconds(item));
    return { text: joined(...[plain(status), ...facts, describe(value.data, new Map()), ...times].filter(Boolean).slice(0, 3)) };
  }

  function found(key, list, total) {
    if (!list.length) return { text: "no " + key };
    if (list[0]?.outcome) {
      const counts = new Map();
      for (const item of list) counts.set(item.outcome, (counts.get(item.outcome) ?? 0) + 1);
      return {
        text: [...counts].map(([name, number]) => (list.length > 1 ? number + " " : "") + plain(name)).join(", "),
        attention: list.some((item) => !GOOD.includes(item.outcome)),
      };
    }
    const labels = list.map((item) => !item || typeof item !== "object" ? String(item) : item.state !== undefined ? reading(item) :
      excerpt(String(item.name ?? item.title ?? item.text ?? item.label ?? ""))).filter(Boolean);
    const all = total + " " + key;
    if (!labels.length || new Set(labels).size < labels.length) return { text: all };
    // One row of an analysis: its numbers are the answer. The unit is sure only when there is one.
    const only = list.length === 1 && list[0]?.state === undefined ? Object(list[0]) : {};
    const values = Object.entries(only).filter(([, value]) => typeof value === "number");
    const numbers = values.map(([name, value]) => " · " + plain(name) + " " + Number(value.toFixed(2))).join("") +
      (values.length === 1 && only.unit ? " " + only.unit : "");
    const text = labels.slice(0, 6).join(", ") + numbers;
    return { text: total > (list[0]?.state === undefined ? 1 : 3) ? all + ": " + text : text,
      names: list.map((item) => item?.name) };
  }

  function openSheet(frames) {
    const sheet = node("dialog", "trace-sheet"), head = node("header"), body = node("div");
    sheet.setAttribute("aria-label", "All events");
    head.append(node("h2", "", "All events"), iconButton("close", "Close", () => sheet.close()));
    const viewer = BratanDebug.create();
    for (const frame of frames) viewer.append(frame);
    body.append(viewer.element);
    sheet.append(head, body);
    sheet.addEventListener("click", (event) => { if (event.target === sheet) sheet.close(); });
    sheet.addEventListener("close", () => sheet.remove());
    document.body.append(sheet);
    sheet.showModal();
  }

  // One line that opens. It stays hidden until set() says what it holds: the text, the result
  // after an arrow, how long the step took, and parts(), which draws the inside of an open one.
  function bubble(kind, title, className = "") {
    const element = node("details", ("trace " + className).trim()), summary = node("summary");
    const icon = node("span", "trace-icon"), line = node("span", "trace-line"), time = node("span", "trace-time");
    let detail;
    element.hidden = true;
    summary.append(icon, line, time);
    element.append(summary);
    const render = () => {
      if (!element.open) return;
      element.querySelector(".trace-detail")?.remove();
      const box = node("div", "trace-detail");
      box.append(...detail());
      element.append(box);
    };
    element.addEventListener("toggle", render);
    return { element, set(text, result, ms, parts) {
      // Readings name their targets themselves.
      const repeated = text && (text === result?.text ||
        result?.names && text.split(/ · |, |; /).every((name) => result.names.includes(name)));
      const asked = node("span");
      asked.append(...(title ? [node("b", "", title)] : []), text && !repeated ? (title ? " " : "") + text : "");
      line.replaceChildren(asked, ...(result?.text ?
        [node("span", result.main ? "trace-main" : "", (result.arrow ?? "→") + " " + result.text)] : []));
      time.textContent = ms >= 100 ? seconds(ms) : "";
      element.classList.toggle("attention", Boolean(result?.attention));
      setIcon(icon, result?.attention ? "attention" : kind);
      element.hidden = false;
      if (detail === parts) return;  // What is open stays as the reader left it.
      detail = parts;
      render();
    } };
  }

  // One line of a timeline: its parts as [from, to, class], on a track as long as span.
  function row(className, labels, span, parts, ms) {
    const line = node("div", "trace-row " + className), track = node("span", "trace-bar");
    for (const [from, to, kind = ""] of parts) {
      if (!(to > from)) continue;
      const mark = node("i", kind);
      mark.style.left = from / span * 100 + "%";
      mark.style.width = (to - from) / span * 100 + "%";
      mark.title = seconds(to - from);
      track.append(mark);
    }
    line.append(...labels.map((label) => node("span", "", label)), track, node("span", "", seconds(ms)));
    return line;
  }

  function legend(model, other, facts = "") {
    const line = node("p", "trace-facts");
    line.append(node("span", "trace-key", model), node("span", "trace-key other", other),
      ...(facts ? [node("span", "", facts)] : []));
    return line;
  }

  // live: the turn is still going on, so what has no end yet is awaited. spoken: by voice, whose
  // timing, with all about STT and TTS, comes last.
  function create({ live = false, spoken = false } = {}) {
    const element = node("div", "trace-group"), steps = node("div", "trace-steps");
    const heard = bubble("heard", "STT"), said = bubble("said", "TTS"), other = bubble("note", "");
    const input = bubble("model", "Text LLM input", "model"), output = bubble("model", "Text LLM output", "model");
    const frames = [], names = new Map(), calls = new Map(), rounds = [];
    let voice, request, amount, chosen, google, change, finished = NaN, seen = 0;
    element.append(heard.element, input.element, steps, output.element, other.element, said.element);
    const events = () => [allEvents()];
    if (spoken) {
      heard.set("", null, 0, events);  // The words are here already.
      said.set("…", null, 0, events);
    }

    // The model calls devices by handles. Its catalog and the results name them.
    function learnNames(items) {
      if (items.length < seen) seen = 0;
      for (const item of items.slice(seen)) {
        const text = JSON.stringify(item).replaceAll('\\"', '"');
        for (const match of text.matchAll(/\["([a-z]+_[0-9a-f]{8,})","([^"]+)"|"(?:handle|id)": ?"([^"]+)"(?:, ?"entity_id": ?"[^"]*")?, ?"(?:name|text)": ?"([^"]+)"/g)) {
          const name = match[2] ?? match[4];
          if (!isId(name)) names.set(match[1] ?? match[3], name);  // A list of targets looks like a catalog row.
        }
      }
      seen = items.length;
    }

    function allEvents() {
      const button = node("button", "trace-all", "All " + count(frames.length, "event"));
      button.type = "button";
      button.addEventListener("click", () => openSheet(frames));
      return button;
    }

    const showInput = () => given(request);
    const until = (round) => round.toolsEnd ?? round.end;
    const bars = (list, zero) => list.filter((round) => round.end).flatMap((round) => [
      [round.start - zero, round.end - zero], [round.end - zero, until(round) - zero, "other"]]);
    // A voice turn's times count from the end of the user's speech.
    const at = (name) => typeof voice.data[name + "_ms"] === "number" ? voice.data[name + "_ms"] : NaN;

    function showModel() {
      element.classList.toggle("modelled", rounds.length > 0);
      if (!rounds.length) return other.set(count(frames.length, "event"), null, 0, () => [allEvents()]);
      other.element.hidden = true;
      const done = rounds.filter((round) => round.end), start = rounds[0].start, last = rounds.at(-1), first = rounds[0].timing;
      const sum = (name) => rounds.reduce((total, round) => total + (round.timing?.[name] ?? 0), 0);
      const written = sum("output_tokens"), reasoning = sum("reasoning_tokens");
      if (request) input.set(joined(request.model, request.reasoning?.effort), { arrow: "←", text: !first?.input_tokens ? amount :
        short(first.input_tokens, "k") + " tokens, " + Math.round(100 * (first.cached_tokens ?? 0) / first.input_tokens) + "% cached" },
      voice ? start - voice.zero - at("stt_final") : 0, showInput);
      const end = Math.max(start, ...done.map(until)), waiting = live && (!last.end || last.calls.length);
      output.set(waiting ? "…" : count(rounds.length, "round"), null, waiting ? 0 : end - start, () => [
        ...done.map((round, index) => row("", [String(index + 1), round.calls.join(", ") || "Reply"],
          Math.max(1, end - start), bars([round], start), until(round) - round.start)),
        legend("model", "tools", written ? count(written, "token") + (reasoning ? ", " + reasoning + " of them reasoning" : "") : ""),
        ...(last.output ? [part("Output", last.output)] : []), allEvents()]);
    }

    // Where the time went, from the last word of the user to the first of the reply.
    function turnRows() {
      const model = bars(voice.rounds, voice.zero), alone = google && !model.length ? bars([google], voice.zero) : [];
      const [first] = [...model, ...alone], choice = chosen ? bars([chosen], voice.zero) : [];
      const lines = [["Pause", [[0, at("confirmed"), "other"]]], ["STT", [[at("tentative_endpoint"), at("stt_final")]]],
        ["Input", first ? [[at("stt_final"), first[0], "other"], ...choice] : []], ["Text LLM", model], ["Google", alone],
        ["TTS", [[at("agent_first_text"), at("tts_first_audio")]]], ["Speaker", [[at("ttfu"), at("playing"), "other"]]]]
        .map(([name, items]) => [name, items.filter(([from, to]) => from >= 0 && to > from)]).filter(([, items]) => items.length);
      const span = Math.max(1, ...lines.flatMap(([, items]) => items.map(([, to]) => to)));
      return lines.map(([name, items]) => row("turn", [name], span, items, Math.max(...items.map(([, to]) => to)) - items[0][0]));
    }

    function showVoice(data) {
      const route = (name) => data.summary?.find((line) => line.startsWith(name + ": "))?.slice(name.length + 2) ?? "";
      const told = (text) => text && !TROUBLE.test(text) ? [node("p", "trace-route", text)] : [];  // Trouble is in the line itself.
      const speech = (ms) => ms > 0 ? seconds(ms) + " of speech" : "";
      const details = (about) => part("Details", Object.fromEntries(Object.entries(data)
        .filter(([key]) => key !== "summary" && HEARD.test(key) === about)));
      const stt = route("STT"), tts = route("TTS"), sound = data.playing_ms ?? data.ttfu_ms, played = typeof sound === "number";
      heard.set(joined(data.stt_model ?? plain(data.stt ?? ""), speech(data.speech_ms),
        data.speculations > 1 ? count(data.speculations - 1, "pause") : ""),
      TROUBLE.test(stt) ? { text: stt, attention: true } : null, at("stt_final") - at("tentative_endpoint"),
      () => [...told(stt), details(true)]);
      said.set(joined(data.tts_model, speech(data.reply_audio_ms)), {
        text: joined(played ? "first sound at " + seconds(sound) : "no sound", data.outcome === "stopped" ? "stopped" : "",
          TROUBLE.test(tts) ? tts : ""),
        attention: !played || TROUBLE.test(tts), main: true,
      }, at("tts_first_audio") - at("agent_first_text"), () => [...turnRows(),
        legend("models", "waiting, tools", data.playing_ms ? "sent at " + seconds(data.ttfu_ms) : ""), ...told(tts), details(false)]);
    }

    function addCalls(items, round, when) {
      const box = node("div", "trace-round"), dot = node("i");
      for (const item of items) {
        const args = parse(item.arguments), text = describe(args, names), title = words(item.name);
        const step = bubble(WRITES.test(item.name) ? "act" : "look", title);
        const show = (result, ms = 0, told, done) => step.set(text, result, ms, () => [part("Arguments", args),
          ...(told ? [part("Result", told)] : []), ...(done ? [part("What the devices did", done)] : [])]);
        show(live ? { text: "…" } : NOTHING);
        calls.set(item.call_id, { args, round, show });
        round.calls.push(title);
        box.append(step.element);
      }
      dot.title = when || "Round " + rounds.length + " · " + seconds(round.end - round.start);
      box.prepend(dot);
      steps.append(box);
    }

    function append(frame) {
      frames.push(frame);
      const { label, data } = frame, now = frame.created ? Date.parse(frame.created) : Date.now();
      if (label === "OpenAI Responses request") {
        learnNames(data.input);
        if (!request) amount = size(JSON.stringify([data.input, data.tools ?? []]));
        request ??= data;
        if (rounds.length && !rounds.at(-1).end) rounds.pop();  // Refused, and sent again without cache options.
        rounds.push({ start: now, calls: [] });
      } else if (label === "OpenAI round timing") {
        // What follows a Google Maps result is not kept, only its timing.
        if (data.round > rounds.length) {
          rounds.push({ start: now - data.done_ms, end: now, calls: [] });
          finished = now;
        }
        rounds.at(-1).timing = data;
      } else if (label === "OpenAI Responses output" && rounds.length) {
        const round = rounds.at(-1), asked = data.filter((item) => item.type === "function_call");
        finished = now;
        round.end = now;
        round.output = data;
        if (asked.length) addCalls(asked, round);
      } else if (label === "Prompt selection") {
        const { model, ms, offered, devices, error } = data, step = bubble("choose", label);
        chosen = { start: now - ms, end: now };
        step.set(model ?? "", error ? { text: error, attention: true } : { text: data.google ? "a question for Google" :
          joined(offered.map(plain).join(", ") || "no tools", devices && count(devices, "device")) }, ms ?? 0, () => [
          ...(data.input ? selected(data.input) : []), ...(error ? [] : [part("Answers", data.likely),
            part("Chosen", { tools: offered, can_ask_for: data.others, devices: data.listed }),
            node("p", "trace-facts", count(data.questions, "question") + ", " + count(data.tokens, "token"))])]);
        steps.append(step.element);
      } else if (label === "Calls made ahead") {
        addCalls(data, { end: now, calls: [] }, "Before the model");
      } else if (label === "Home Assistant tool results") {
        for (const item of data) {
          const call = calls.get(item.call_id);
          if (!call) continue;
          const value = parse(item.output);
          call.round.toolsEnd = now;
          call.show(outcome(value, call.args), now - call.round.end, value);
          if (value?.applied) change = { ...call, told: value };
          calls.delete(item.call_id);
        }
      } else if (label === "What the devices did" && change) {
        finished = now;  // The agent waits for them, though its words are out.
        change.show(outcome(data, change.args), data.ms, change.told, data);
      } else if (label === "Voice turn timing") {
        // The agent's last output is on both clocks, so it tells when the speech ended on this one.
        voice = { data, rounds: [...rounds], zero: finished - data.agent_finished_ms };
        showVoice(data);
      } else if (!QUIET.test(label)) {
        if (label === "Google answer timing") {  // Google wrote the end of this reply.
          google = { start: now - data.done_ms, end: now };
          finished = now;
        }
        const step = bubble("note", label);
        step.set("", typeof data?.approved === "boolean" ? { text: data.approved ? "approved" : "not approved" } :
          outcome(data ?? "", {}), data?.ms ?? 0, () => [part("Event", data)]);
        steps.append(step.element);
      }
      showModel();
    }

    // The turn is over, or was stopped: what has not come will not come.
    function end() {
      live = false;
      for (const call of calls.values()) call.show(NOTHING);
      if (!voice) heard.element.hidden = said.element.hidden = true;
      showModel();
    }

    return { element, append, end };
  }

  return { create };
})();
