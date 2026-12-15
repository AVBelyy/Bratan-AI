const { test } = require("node:test");
const assert = require("node:assert/strict");
const { readFileSync } = require("node:fs");
const { resolve } = require("node:path");
const vm = require("node:vm");

test("usage inspection selects cumulative spending by category and tokens at the hovered time", () => {
  const context = vm.createContext({ window: { setInterval() {} } });
  vm.runInContext(readFileSync(resolve(__dirname, "../bratan/bratan_ai/static/usage.js"), "utf8"), context);
  const { cumulativeUsage, usageIndexAt } = context;
  const receipts = [
    [199, 50, 1000, 100, "text_reported"],
    [200, 70, null, null, "transcription_estimated"],
    [232, 5, null, null, "speech_reported"],
    [249, 95, 400, 80, "text_reported"],
    [249, 10, 40, 0, "live_reported"],
    [270, 80, null, null, "unpriced"],
    [285, 10, null, null, "speech_reserved"],
    [290, 15, null, null],
    [301, 123, null, null, "speech_estimated"],
  ];
  const points = cumulativeUsage(receipts, 200, 300);
  assert.equal(usageIndexAt(points, 199), -1);
  assert.equal(points[usageIndexAt(points, 248)].amount, 75);
  assert.equal(points[usageIndexAt(points, 248)].input, null);
  const atReceipt = points[usageIndexAt(points, 249)];
  assert.equal(atReceipt.amount, 180);
  assert.deepEqual({ ...atReceipt.costs }, { STT: 70, LLM: 105, TTS: 5, Other: 0 });
  assert.equal(atReceipt.input, 440);
  assert.equal(atReceipt.output, 80);
  assert.equal(points.at(-1).amount, 285);
  assert.deepEqual({ ...points.at(-1).costs }, { STT: 70, LLM: 105, TTS: 5, Other: 105 });
  const monthly = cumulativeUsage(receipts, 100, 300);
  const monthlyPoint = monthly[usageIndexAt(monthly, 249)];
  assert.equal(monthlyPoint.input, 1440);
  assert.equal(monthlyPoint.costs.LLM, 155);
  assert.equal(usageIndexAt([], 250), -1);
});

test("usage loads categorized receipts for both charts and shows when prices were read", async () => {
  const prices = {};
  const usage = {
    as_of: "2028-02-29T12:00:00Z",
    daily: {},
    monthly: {},
    receipts: [["2028-02-29T09:00:00Z", 8_000, null, null, "speech_estimated"]],
    costs: { admin_key: true, synced: "2028-02-29T11:00:00Z", unpriced: 2 },
  };
  const context = vm.createContext({
    window: { setInterval() {} },
    document: { querySelectorAll: () => [] },
    el: () => prices,
    api: async () => ({ json: async () => usage }),
    showStatus() {},
  });
  vm.runInContext(readFileSync(resolve(__dirname, "../bratan/bratan_ai/static/usage.js"), "utf8"), context);
  context.loadUsageChartLibrary = async () => {};
  const charts = new Map();
  context.renderUsage = (period, _limit, asOf, receipts) => charts.set(period, { asOf, receipts });
  await context.loadUsage();
  for (const period of ["daily", "monthly"]) {
    const { asOf, receipts } = charts.get(period);
    assert.equal(asOf, Date.parse(usage.as_of));
    assert.deepEqual([...receipts[0]], [Date.parse(usage.receipts[0][0]), 8_000, null, null, "speech_estimated"]);
  }
  const read = vm.runInContext('usageTime.format(new Date("2028-02-29T11:00:00Z"))', context);
  assert.equal(prices.textContent, "Costs are based on OpenAI's prices, read " + read + " UTC.");
  usage.costs = { admin_key: false, synced: null, unpriced: 2 };
  await context.loadUsage();
  assert.equal(prices.textContent, "Costs are based on OpenAI's prices.");
  assert.deepEqual([0, 499, 1_000, 67_756].map(context.formatUsageCost),
    ["$0.00", "<$0.001", "$0.001", "$0.068"]);
  assert.deepEqual([0, 0.0003, 0.067756, 0.25].map(context.formatUsagePercent),
    ["0%", "<0.1%", "6.8%", "25%"]);
  assert.deepEqual([0, 499, 500, 9_249, 123_456_789].map(context.formatCents),
    ["0.0¢", "<0.1¢", "0.1¢", "0.9¢", "12,345.7¢"]);
});

test("usage scales both axes to the visible peak with matching ticks", () => {
  const context = vm.createContext({ window: { setInterval() {} } });
  vm.runInContext(readFileSync(resolve(__dirname, "../bratan/bratan_ai/static/usage.js"), "utf8"), context);
  const { usageAxisScale } = context;
  const limit = 1_000_000;
  const [total, totalPercent] = usageAxisScale(67_756, limit);
  const [stt, sttPercent] = usageAxisScale(42_841, limit);
  assert.equal(total.max, 80_000);
  assert.equal(stt.max, 60_000);
  assert.equal(totalPercent.max, 8);
  assert.equal(sttPercent.max, 6);
  assert.equal(sttPercent.interval, (stt.interval / limit) * 100);
  const [small, smallPercent] = usageAxisScale(8, limit);
  assert.equal(small.max, 10);
  assert.equal(small.axisLabel.formatter(small.interval, 1), "<$0.001");
  assert.equal(small.axisLabel.formatter(2 * small.interval, 2), "");
  assert.equal(smallPercent.axisLabel.formatter(smallPercent.interval, 1), "<0.1%");
  assert.ok(usageAxisScale(1_200_000, limit)[0].max > 1_200_000);
  assert.ok(usageAxisScale(0, limit)[0].max >= limit);
  assert.equal(usageAxisScale(0, 0)[1].show, false);
});
