const { test } = require("node:test");
const assert = require("node:assert/strict");
const { readFileSync } = require("node:fs");
const { resolve } = require("node:path");
const vm = require("node:vm");

test("a late backend result stays beside its original utterance and updates without duplicates", () => {
  const messages = [];
  const context = vm.createContext({
    window: { addEventListener() {} },
    scrollConversation() {},
    addMessage(role, text) {
      const message = { container: {}, text, setText(value) { this.text = value; } };
      messages.push(message);
      return message;
    },
  });
  vm.runInContext(readFileSync(resolve(__dirname, "../bratan/bratan_ai/static/live.js"), "utf8"), context);
  const placements = [];
  const call = { results: new Map(), inputs: new Map([
    ["first", { container: { after: (node) => placements.push(["first", node]) } }],
    ["interruption", { container: { after: (node) => placements.push(["interruption", node]) } }],
  ]) };
  const show = vm.runInContext("showLiveResult", context);
  show(call, { id: "first", text: "Saved." });
  show(call, { id: "interruption", text: "Confirmed." });
  show(call, { id: "first", text: "Saved the preference." });
  assert.equal(messages.length, 2);
  assert.equal(messages[0].text, "Saved the preference.");
  assert.deepEqual(placements.map(([id]) => id), ["first", "interruption"]);
});
