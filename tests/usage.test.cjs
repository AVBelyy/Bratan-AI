const { test } = require("node:test");
const assert = require("node:assert/strict");
const { readFileSync } = require("node:fs");
const { resolve } = require("node:path");
const vm = require("node:vm");

test("usage inspection selects cumulative spending and available tokens at the hovered time", () => {
  const context = vm.createContext({ window: { setInterval() {} } });
  vm.runInContext(readFileSync(resolve(__dirname, "../bratan/bratan_ai/static/usage.js"), "utf8"), context);
  const { cumulativeUsage, usageIndexAt } = context;
  const receipts = [
    [199, 50, 1000, 100],
    [200, 70, null, null],
    [249, 95, 400, 80],
    [249, 10, 40, 0],
    [270, 80, 600, 20],
  ];
  const points = cumulativeUsage(receipts, 200, 300);
  assert.equal(usageIndexAt(points, 199), -1);
  assert.equal(points[usageIndexAt(points, 248)].amount, 70);
  assert.equal(points[usageIndexAt(points, 248)].input, null);
  const atReceipt = points[usageIndexAt(points, 249)];
  assert.equal(atReceipt.amount, 175);
  assert.equal(atReceipt.input, 440);
  assert.equal(atReceipt.output, 80);
  assert.equal(points[usageIndexAt(points, 300)].amount, 255);
  const monthly = cumulativeUsage(receipts, 100, 300);
  assert.equal(monthly[usageIndexAt(monthly, 249)].input, 1440);
  assert.equal(usageIndexAt([], 250), -1);
});

test("spending breakdown groups costs and orders each period by amount", async () => {
  const elements = { "daily-breakdown": {}, "monthly-breakdown": {} };
  const usage = {
    as_of: "2028-02-29T12:00:00Z",
    daily: {},
    monthly: {},
    receipts: [],
    daily_breakdown: {
      live_reported: 500_000, live_estimated: 50_000, text_reported: 260_500,
      speech_reported: 175_000, speech_estimated: 9_200, transcription_estimated: 17_900,
    },
  };
  usage.monthly_breakdown = {
    ...usage.daily_breakdown, text_reported: 800_000,
    text_reserved: 10_000, speech_reserved: 10_000,
  };
  const context = vm.createContext({
    window: { setInterval() {} },
    document: { querySelectorAll: () => [] },
    el: (id) => elements[id],
    api: async () => ({ json: async () => usage }),
    showStatus() {},
  });
  vm.runInContext(readFileSync(resolve(__dirname, "../bratan/bratan_ai/static/usage.js"), "utf8"), context);
  context.renderUsage = () => {};
  await context.loadUsage();
  assert.deepEqual(elements["daily-breakdown"], {
    textContent: "Audio LLM $0.55 · Text LLM $0.26 · TTS $0.18 · STT $0.02",
    hidden: false,
  });
  // What is only reserved follows what was spent.
  assert.deepEqual(elements["monthly-breakdown"], {
    textContent: "Text LLM $0.80 · Audio LLM $0.55 · TTS $0.18 · STT $0.02 · Reserved $0.02",
    hidden: false,
  });
  assert.equal(context.formatUsageCost(1_000), "<$0.01");
  assert.deepEqual([0, 499, 500, 9_249, 123_456_789].map(context.formatCents),
    ["0.0¢", "<0.1¢", "0.1¢", "0.9¢", "12,345.7¢"]);
  usage.daily_breakdown = {};
  await context.loadUsage();
  assert.deepEqual(elements["daily-breakdown"], { textContent: "", hidden: true });
});
