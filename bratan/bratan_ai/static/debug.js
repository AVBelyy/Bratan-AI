"use strict";

// Every raw event of a debug trace, for the side sheet that trace.js opens. The stored trace stays
// intact. Only its presentation is condensed here. jsonBlock() draws JSON for the other pages too.
const BratanDebug = (() => {
  const json = (value) => JSON.stringify(value, null, 2) ?? String(value);
  const parse = (value) => {
    if (typeof value !== "string") return value;
    try { return JSON.parse(value); } catch { return value; }
  };

  // A text's words before its JSON, the data and the words after it, such as a catalog's. Without
  // JSON it is all words. Brackets in a sentence, as in "see [1]", are no JSON.
  function around(text) {
    const start = text.search(/[\[{]\s*["\[{]/), end = Math.max(text.lastIndexOf("]"), text.lastIndexOf("}")) + 1;
    const data = start < 0 ? null : parse(text.slice(start, end));
    return data && typeof data === "object" ? [text.slice(0, start).trim(), data, text.slice(end).trim()] : [text];
  }

  function requestDelta(previous, current) {
    let common = 0;
    while (common < previous.length && common < current.length &&
      JSON.stringify(previous[common]) === JSON.stringify(current[common])) common++;
    return { common, added: current.slice(common) };
  }

  function tokens(value, source = json(value)) {
    const result = [];
    const pattern = /"(?:\\.|[^"\\])*"\s*:|"(?:\\.|[^"\\])*"|\b(?:true|false|null)\b|-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?/g;
    let offset = 0;
    for (const match of source.matchAll(pattern)) {
      if (match.index > offset) result.push({ text: source.slice(offset, match.index) });
      const text = match[0];
      const kind = text.endsWith(":") ? "key" : text.startsWith('"') ? "string" :
        ["true", "false", "null"].includes(text) ? "literal" : "number";
      result.push({ text, kind });
      offset = match.index + text.length;
    }
    if (offset < source.length) result.push({ text: source.slice(offset) });
    return result;
  }

  function node(tag, className, text) {
    const result = document.createElement(tag);
    if (className) result.className = className;
    if (text !== undefined) result.textContent = text;
    return result;
  }

  function colored(target, parts) {
    for (const { text, kind } of parts) target.append(node("span", kind ? "debug-token-" + kind : "", text));
    return target;
  }

  function code(value) {
    const pre = node("pre", "debug-code");
    pre.append(colored(node("code"), tokens(value)));
    return pre;
  }

  // JSON whose short lists and objects stay on one line. used is what the line already holds.
  function compact(value, room, step, indent = "", used = 0) {
    if (!value || typeof value !== "object") return JSON.stringify(value) ?? "null";
    const list = Array.isArray(value), [open, close] = list ? "[]" : "{}";
    const lines = (space, inner) => Object.entries(value).map(([key, item]) => {
      const name = list ? "" : JSON.stringify(key) + ": ";
      return name + compact(item, space, step, inner, inner.length + name.length);
    });
    const flat = open + lines(Infinity, "").join(", ") + close;
    if (used + flat.length < room) return flat;
    const inner = indent + step;
    return open + "\n" + lines(room, inner).map((line) => inner + line).join(",\n") + "\n" + indent + close;
  }

  function jsonBlock(value) {
    const phone = window.matchMedia("(max-width: 660px)").matches;
    return colored(node("pre", "json"), tokens(value, compact(value, phone ? 37 : 84, phone ? " " : "  ")));
  }

  function disclosure(title, render, open = false) {
    const details = node("details", "debug-disclosure");
    details.append(node("summary", "", title));
    let rendered = false;
    const load = () => {
      if (!details.open || rendered) return;
      rendered = true;
      render(details);
    };
    details.addEventListener("toggle", load);
    details.open = open;
    load();
    return details;
  }

  // Browsers offer the Clipboard API only over HTTPS. The helper stays near the button, because an
  // open dialog lets nothing outside it be selected.
  async function copyText(text, near) {
    if (navigator.clipboard) return navigator.clipboard.writeText(text);
    const area = node("textarea", "copy-source");
    area.value = text;
    area.readOnly = true;
    near.append(area);
    area.select();
    area.setSelectionRange(0, text.length);
    const copied = document.execCommand("copy");
    area.remove();
    if (!copied) throw new Error("Copy unavailable");
  }

  function copyButton(value, label = "Copy JSON") {
    const button = node("button", "debug-copy", label);
    button.type = "button";
    button.addEventListener("click", async () => {
      try {
        await copyText(typeof value === "string" ? value : json(value), button.parentNode);
        button.textContent = "Copied";
      } catch {
        button.textContent = "Copy unavailable · select the text";
      }
    });
    return button;
  }

  function raw(value, title = "Full JSON") {
    return disclosure(title, (details) => details.append(copyButton(json(value)), code(value)));
  }

  function preview(value) {
    if (Array.isArray(value)) return value.length + " items";
    if (value && typeof value === "object") return Object.keys(value).length + " fields";
    const text = typeof value === "string" ? value : json(value);
    return text.length > 110 ? text.slice(0, 110) + "…" : text;
  }

  function tree(value) {
    if (typeof value === "string") {
      const data = parse(value);  // Some arguments hold JSON in a string.
      return data && typeof data === "object" ? code(data) : node("pre", "debug-prose", value);
    }
    if (!value || typeof value !== "object") return code(value);
    const list = node("div", "debug-tree");
    for (const [key, item] of Object.entries(value)) {
      if (item && typeof item === "object") {
        list.append(disclosure(key + " · " + preview(item), (details) => details.append(tree(item))));
      } else {
        const row = node("div", "debug-field");
        row.append(node("strong", "", key), tree(item));
        list.append(row);
      }
    }
    return list;
  }

  function textContent(parent, content) {
    if (typeof content === "string") {
      const [before, data, after] = around(content);
      if (!data) return parent.append(node("pre", "debug-prose", content));
      if (before) parent.append(node("p", "debug-caption", before));
      parent.append(tree(data));
      if (after) parent.append(node("p", "debug-caption", after));
    } else if (Array.isArray(content)) {
      for (const part of content) {
        if (part.text !== undefined) textContent(parent, part.text);
        else parent.append(tree(part));
      }
    } else parent.append(tree(content));
  }

  function itemTitle(item, calls) {
    if (item.type === "function_call") return "Tool call · " + item.name;
    if (item.type === "function_call_output") return "Tool result · " + (calls.get(item.call_id) || item.call_id);
    if (item.type === "reasoning") return "Reasoning · " + (item.summary?.length ? "summary" : "no public summary");
    return ({ system: "System", developer: "Developer", user: "User", assistant: "Assistant" })[item.role] || item.type || "Message";
  }

  function message(item, calls, collapsed = false) {
    let title = itemTitle(item, calls);
    if (collapsed && item.role && typeof item.content === "string") {
      const excerpt = item.content.replace(/\s+/g, " ").trim();
      if (excerpt) title += " · " + (excerpt.length > 100 ? excerpt.slice(0, 100) + "…" : excerpt);
    }
    const value = item.type === "function_call" ? parse(item.arguments) :
      item.type === "function_call_output" ? parse(item.output) : null;
    const failed = value && typeof value === "object" && (value.error ||
      ["blocked", "uncertain", "unknown", "insufficient_data", "needs_narrowing"].includes(value.outcome ?? value.status));
    const entry = disclosure(title + (failed ? " · attention" : ""), (details) => {
      if (item.call_id) details.append(node("p", "debug-caption", item.call_id));
      if (value !== null) details.append(tree(value));
      else if (item.type === "reasoning") {
        textContent(details, item.summary || []);
        if (!item.summary?.length) details.append(node("p", "debug-caption", "The provider did not return a public reasoning summary."));
      } else textContent(details, item.content ?? item);
      details.append(raw(item, "Full message JSON"));
    }, !collapsed && item.type !== "reasoning");
    entry.classList.add("debug-message", "debug-role-" + (item.role || item.type || "event"));
    if (failed) entry.classList.add("debug-error");
    return entry;
  }

  function create() {
    const root = node("div", "debug-frame");
    const toolbar = node("div", "debug-toolbar");
    const count = node("strong", "debug-caption", "Trace");
    const search = node("input", "debug-search");
    search.type = "search";
    search.placeholder = "Filter trace…";
    search.setAttribute("aria-label", "Filter debug trace");
    const empty = node("p", "debug-caption", "No matching events. Clear the filter to show all events.");
    empty.hidden = true;
    const rows = [], frames = [], calls = new Map();
    let previousInput = [], previousTools, round = 0;
    const filter = () => {
      const query = search.value.trim().toLocaleLowerCase();
      for (const row of rows) row.element.hidden = Boolean(query && !row.text.includes(query));
      const visible = rows.filter((row) => !row.element.hidden).length;
      empty.hidden = visible > 0;
      count.textContent = (query ? visible + " of " : "") + frames.length +
        (frames.length === 1 ? " event" : " events");
    };
    search.addEventListener("input", filter);
    // Resolve on click so live traces include events received after creation.
    const copyTrace = node("button", "debug-copy", "Copy trace");
    copyTrace.type = "button";
    copyTrace.addEventListener("click", async () => {
      try { await copyText(json(frames), toolbar); copyTrace.textContent = "Copied"; }
      catch { copyTrace.textContent = "Copy unavailable"; }
    });
    toolbar.append(count, search, copyTrace);
    root.append(toolbar, empty);

    function append(frame) {
      frames.push(frame);
      const data = frame.data;
      const card = node("article", "debug-event");
      const header = node("div", "debug-event-header");
      const isRequest = data && Array.isArray(data.input);
      const title = isRequest ? (frame.label.startsWith("Consent check") ? "Consent check" :
        "Model request · Round " + (++round)) : frame.label;
      header.append(node("strong", "", title));
      if (frame.created) {
        const time = node("time", "debug-caption", new Date(frame.created).toLocaleTimeString());
        time.dateTime = frame.created;
        time.title = frame.created;
        header.append(time);
      }
      card.append(header);
      // A frame's own one-line summaries, such as which speech providers a turn used.
      const summary = data && Array.isArray(data.summary) ? data.summary : [];
      for (const line of summary) if (typeof line === "string") card.append(node("p", "debug-caption", line));
      if (isRequest) {
        const { input, tools, ...settings } = data;
        const delta = requestDelta(previousInput, input);
        card.append(node("p", "debug-caption", [data.model, data.reasoning?.effort,
          input.length + " input messages", delta.common + " unchanged"].filter(Boolean).join(" · ")));
        card.append(disclosure("Conversation context · " + input.length + " messages", (details) => {
          if (delta.common) details.append(disclosure("Unchanged prefix · " + delta.common + " messages", (prefix) => {
            for (const item of input.slice(0, delta.common)) prefix.append(message(item, calls, true));
          }));
          for (const item of delta.added) details.append(message(item, calls, true));
        }));
        if (tools) {
          const unchanged = JSON.stringify(tools) === JSON.stringify(previousTools);
          card.append(disclosure("Tool definitions · " + tools.length + (unchanged ? " · unchanged" : ""), (details) => {
            for (const tool of tools) details.append(disclosure(tool.name || tool.type, (definition) => definition.append(tree(tool), raw(tool))));
          }));
        }
        card.append(disclosure("Request settings", (details) => details.append(tree(settings))));
        previousInput = input;
        previousTools = tools;
      } else if (Array.isArray(data)) {
        for (const item of data) {
          if (!item || typeof item !== "object") {
            card.append(tree(item));
            continue;
          }
          if (item.type === "function_call") calls.set(item.call_id, item.name);
          card.append(message(item, calls));
        }
      } else card.append(disclosure("Event details", (details) => details.append(tree(data)), frame.label === "Agent context"));
      card.append(raw(frame, "Full event JSON"));
      root.append(card);
      rows.push({ element: card, text: (frame.label + " " + json(data)).toLocaleLowerCase() });
      copyTrace.textContent = "Copy trace";
      filter();
    }
    return { element: root, append };
  }
  return { create, requestDelta, around, tokens, jsonBlock, copyText, node, parse };
})();
