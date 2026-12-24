const { test } = require("node:test");
const assert = require("node:assert/strict");
const { readFileSync } = require("node:fs");
const { resolve } = require("node:path");
const vm = require("node:vm");
const { Element } = require("./dom.cjs");

const source = readFileSync(resolve(__dirname, "../bratan/bratan_ai/static/hold.js"), "utf8");

function setup(t) {
  t.mock.timers.enable({ apis: ["setTimeout"] });
  const window = new Element("window"), button = new Element("button"), hint = new Element("span");
  window.navigator = {};
  button.style.setProperty = () => {};
  button.getBoundingClientRect = () => ({ left: 100, right: 140, top: 10, bottom: 50 });
  const page = { button, hint, runs: 0, tick: (ms) => t.mock.timers.tick(ms) };
  const context = vm.createContext({ window, setTimeout, clearTimeout });
  vm.runInContext(source, context);
  context.holdToRun(button, hint, () => { page.runs += 1; });
  const send = (target) => (name, event = {}) => {
    for (const listener of target.listeners.get(name) ?? []) {
      listener({ isPrimary: true, button: 0, clientX: 120, clientY: 30, preventDefault() {}, ...event });
    }
  };
  return Object.assign(page, { onButton: send(button), onWindow: send(window) });
}

test("a full hold runs the action once, and needs a new press to run again", (t) => {
  const page = setup(t);
  page.onButton("pointerdown");
  page.tick(999);
  assert.deepEqual([page.runs, page.button.classes], [0, ["holding"]]);
  page.tick(1);
  assert.deepEqual([page.runs, page.button.classes], [1, []]);
  page.tick(5000);
  page.onWindow("pointerup");
  assert.deepEqual([page.runs, page.hint.classes], [1, []]);
  page.onButton("pointerdown");
  page.tick(1000);
  assert.equal(page.runs, 2);
});

test("a short press only shows the hint for a while", (t) => {
  const page = setup(t);
  page.onButton("pointerdown");
  page.tick(900);
  page.onWindow("pointerup");
  assert.deepEqual([page.button.classes, page.hint.classes], [[], ["visible"]]);
  page.tick(2000);
  assert.deepEqual([page.runs, page.hint.classes], [0, []]);
  page.onButton("click", { detail: 0 });  // A screen reader sends only a click.
  assert.deepEqual([page.runs, page.hint.classes], [0, ["visible"]]);
});

test("an interrupted hold does nothing", (t) => {
  const page = setup(t);
  for (const interrupt of [
    () => page.onWindow("pointermove", { clientX: 60 }), () => page.onWindow("pointermove", { clientY: 90 }),
    () => page.onWindow("pointercancel"), () => page.onWindow("blur"), () => page.onButton("blur"),
    () => { page.button.disabled = true; },
  ]) {
    page.onButton("pointerdown");
    page.tick(500);
    interrupt();
    page.tick(5000);
    assert.equal(page.runs, 0);
  }
  page.onButton("pointerdown");  // Still disabled.
  assert.deepEqual(page.button.classes, []);
  page.button.disabled = false;
  page.onButton("pointerdown", { button: 2 });
  page.onButton("pointerdown", { isPrimary: false });
  page.tick(5000);
  assert.equal(page.runs, 0);
  page.onButton("pointerdown");
  page.onWindow("pointermove", { clientX: 150 });  // A finger that trembles is not a finger that left.
  page.tick(1000);
  assert.equal(page.runs, 1);
});

test("Enter and Space are held the same way, and their repeats do not start another hold", (t) => {
  const page = setup(t);
  for (const key of ["Enter", " "]) {
    page.onButton("keydown", { key });
    page.tick(300);
    page.onButton("keyup", { key });
    page.tick(5000);
    assert.equal(page.runs, 0);
  }
  page.onButton("keydown", { key: "Enter" });
  page.tick(1000);
  page.onButton("keydown", { key: "Enter", repeat: true });
  page.tick(5000);
  assert.equal(page.runs, 1);
});
