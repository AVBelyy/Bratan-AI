const { test } = require("node:test");
const assert = require("node:assert/strict");
const { readFileSync } = require("node:fs");
const { resolve } = require("node:path");
const vm = require("node:vm");

const context = vm.createContext({});
vm.runInContext(readFileSync(resolve(__dirname, "../bratan/bratan_ai/static/debug.js"), "utf8"), context);
const debug = vm.runInContext("BratanDebug", context);
const plain = (value) => JSON.parse(JSON.stringify(value));

test("rounds condense only an identical prefix and retain every appended tool message", () => {
  const prefix = [{ role: "system", content: "Instructions" }, { role: "user", content: "Read" }];
  const call = { type: "function_call", call_id: "one", name: "read_home", arguments: '{"targets":[]}' };
  const output = { type: "function_call_output", call_id: "one", output: '{"value":2}' };
  assert.deepEqual(plain(debug.requestDelta(prefix, [...prefix, call, output])), { common: 2, added: [call, output] });
  assert.deepEqual(plain(debug.requestDelta([], prefix)), { common: 0, added: prefix });
});

test("context corrections and removed attachments cannot be mistaken for unchanged messages", () => {
  const previous = [{ role: "user", content: [{ type: "input_image", image_url: "[omitted]" }] }];
  const corrected = [{ role: "user", content: [] }];
  assert.deepEqual(plain(debug.requestDelta(previous, corrected)), { common: 0, added: corrected });
  assert.deepEqual(plain(debug.requestDelta(previous, [])), { common: 0, added: [] });
});

test("syntax highlighting preserves exact JSON, including escaped content and embedded JSON strings", () => {
  const value = { text: 'A "quote"\nwith\ttabs', number: -1.25e-7, flag: true, empty: null,
    arguments: '{"count":3}', output: "plain text", list: [false, 2] };
  const tokens = debug.tokens(value);
  assert.equal(tokens.map((token) => token.text).join(""), JSON.stringify(value, null, 2));
  assert.ok(tokens.some((token) => token.kind === "key"));
  assert.ok(tokens.some((token) => token.kind === "number"));
  assert.ok(tokens.some((token) => token.kind === "literal"));
});

test("a text is its words around its JSON, and brackets in a sentence are words", () => {
  for (const [text, parts] of [
    ['Home: [["lamp","on"]]', ["Home:", [["lamp", "on"]], ""]],
    ['Promises: {"waiting":[]} More are listed.', ["Promises:", { waiting: [] }, "More are listed."]],
    ['{\n  "count": 1\n}', ["", { count: 1 }, ""]],
    ['Use [name] or {}. Data: {"count":1}', ["Use [name] or {}. Data:", { count: 1 }, ""]],
    ["See [1], {} and [", ["See [1], {} and ["]],
    ['Not yet: {"count":', ['Not yet: {"count":']],
    ["", [""]],
  ]) assert.deepEqual(plain(debug.around(text)), parts);
});

test("untrusted trace strings stay literal text with a fixed set of token classes", () => {
  const value = { '<img src=x onerror="alert(1)">': "</code><script>alert(2)</script>", output: "javascript:alert(3)" };
  const tokens = debug.tokens(value);
  assert.equal(tokens.map((token) => token.text).join(""), JSON.stringify(value, null, 2));
  assert.ok(tokens.every((token) => [undefined, "key", "string", "number", "literal"].includes(token.kind)));
});
