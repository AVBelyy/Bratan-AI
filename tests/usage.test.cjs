const { test } = require("node:test");
const assert = require("node:assert/strict");
const { readFileSync } = require("node:fs");
const { resolve } = require("node:path");
const vm = require("node:vm");

test("usage inspection selects cumulative spending by model and tokens at the hovered time", () => {
  const context = vm.createContext({ window: { setInterval() {} } });
  vm.runInContext(readFileSync(resolve(__dirname, "../bratan/bratan_ai/static/usage.js"), "utf8"), context);
  const { cumulativeUsage, usageIndexAt } = context;
  const receipts = [
    [199, 50, 1000, 100, "text_reported", "example-text"],
    [200, 70, null, null, "transcription_estimated", "example-transcribe"],
    [232, 5, null, null, "speech_reported", "example-speech"],
    [249, 95, 400, 80, "text_reported", "example-text"],
    [249, 10, 40, 0, "text_reported", "example-text"],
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
  assert.deepEqual({ ...atReceipt.costs }, {
    "model:example-transcribe": 70, "model:example-text": 105, "model:example-speech": 5,
  });
  assert.equal(atReceipt.input, 440);
  assert.equal(atReceipt.output, 80);
  assert.equal(points.at(-1).amount, 285);
  assert.deepEqual({ ...points.at(-1).costs }, { ...atReceipt.costs, Other: 105 });
  const monthly = cumulativeUsage(receipts, 100, 300);
  const monthlyPoint = monthly[usageIndexAt(monthly, 249)];
  assert.equal(monthlyPoint.input, 1440);
  assert.equal(monthlyPoint.costs["model:example-text"], 155);
  assert.equal(usageIndexAt([], 250), -1);
});

test("usage loads categorized receipts for both charts and shows when prices were read", async () => {
  const prices = {};
  const usage = {
    as_of: "2028-02-29T12:00:00Z",
    daily: {},
    monthly: {},
    receipts: [["2028-02-29T09:00:00Z", 8_000, null, null, "speech_estimated", "gpt-realtime-2.1-mini"]],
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
    assert.deepEqual([...receipts[0]], [Date.parse(usage.receipts[0][0]), ...usage.receipts[0].slice(1)]);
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
  assert.equal(context.usageBalance(1_000_000, 67_756), "$0.932 · 93.2% left");
  assert.equal(context.usageBalance(1_000_000, 0), "$1.00 · 100.0% left");
  assert.equal(context.usageBalance(1_000_000, 1_050_000), "$0.00 · 0.0% left");
  assert.equal(context.usageBalance(0, 0), "Paused");
  assert.deepEqual([0, 499, 500, 9_249, 123_456_789].map(context.formatCents),
    ["0.0¢", "<0.1¢", "0.1¢", "0.9¢", "12,345.7¢"]);
});

test("usage separates recorded models and groups legacy receipts and holds under Other", () => {
  const context = vm.createContext({ window: { setInterval() {} } });
  vm.runInContext(readFileSync(resolve(__dirname, "../bratan/bratan_ai/static/usage.js"), "utf8"), context);
  const { cumulativeUsage } = context;
  const receipts = [
    [100, 1_200, null, null, "transcription_reported", "gpt-transcribe"],
    [200, 2_000, null, null, "transcription_reported", "gpt-live-transcribe"],
    [210, 950, null, null, "transcription_estimated", "gpt-live-transcribe"],
    [300, 3_000, 600, 2, "text_reported", null],
    [310, 100, null, null, "unpriced", null],
    [320, 0, null, null, "transcription_reported", "gpt-live-transcribe"],
  ];
  const monthly = cumulativeUsage(receipts, 0, 320).at(-1);
  const daily = cumulativeUsage(receipts, 300, 320).at(-1);
  assert.deepEqual({ ...monthly.costs }, { "model:gpt-transcribe": 1_200, "model:gpt-live-transcribe": 2_950, Other: 3_100 });
  assert.equal(monthly.amount, 7_250);
  assert.deepEqual({ ...daily.costs }, { Other: 3_100, "model:gpt-live-transcribe": 0 });
  assert.equal(daily.amount, 3_100);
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

test("web search fees appear separately from model tokens in Usage and thread totals", () => {
  const context = vm.createContext({ window: { setInterval() {} } });
  vm.runInContext(readFileSync(resolve(__dirname, "../bratan/bratan_ai/static/usage.js"), "utf8"), context);
  const points = context.cumulativeUsage([
    [20, 550, 250, 50, "text_reported", "gpt-6-luna"],
    [21, 10_000, null, null, "web_search_reported", "web_search"],
  ], 0, 22);
  assert.deepEqual({ ...points.at(-1).costs }, { "model:gpt-6-luna": 550, "model:web_search": 10_000 });
  assert.equal(points.at(-1).input, 250);
  assert.equal(context.usageSeriesStyle("model:web_search").label, "web_search");
  const lines = context.spendingLines({ text_reported: 550, web_search_reported: 10_000 });
  assert.equal(lines[0].label, "web_search");
  assert.equal(lines[0].amount, 10_000);
  assert.equal(lines[1].label, "Text LLM");
});
