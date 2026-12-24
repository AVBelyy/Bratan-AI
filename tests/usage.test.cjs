const { test } = require("node:test");
const assert = require("node:assert/strict");
const { readFileSync } = require("node:fs");
const { resolve } = require("node:path");
const vm = require("node:vm");

test("usage inspection selects cumulative spending by model at the hovered time", () => {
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
  const atReceipt = points[usageIndexAt(points, 249)];
  assert.equal(atReceipt.amount, 180);
  assert.deepEqual({ ...atReceipt.costs }, {
    "model:example-transcribe": 70, "model:example-text": 105, "model:example-speech": 5,
  });
  assert.equal(points.at(-1).amount, 285);
  assert.deepEqual({ ...points.at(-1).costs }, { ...atReceipt.costs, Other: 105 });
  const monthly = cumulativeUsage(receipts, 100, 300);
  const monthlyPoint = monthly[usageIndexAt(monthly, 249)];
  assert.equal(monthlyPoint.costs["model:example-text"], 155);
  assert.equal(usageIndexAt([], 250), -1);
});

test("daily and monthly chart tooltips show only costs, ranked at the hovered time with three decimals", () => {
  function element() {
    return {
      children: [], listeners: new Map(), style: { setProperty() {} }, textContent: "",
      clientWidth: 500, clientHeight: 200, offsetWidth: 100, offsetTop: 0,
      append(...children) { this.children.push(...children); },
      replaceChildren(...children) { this.children = children; },
      addEventListener(name, callback) { this.listeners.set(name, callback); },
      setAttribute() {}, removeAttribute() {},
      getBoundingClientRect() { return { left: 0, top: 0 }; },
    };
  }
  const chart = {
    setOption() {}, dispatchAction() {}, on() {},
    convertToPixel: (_axis, value) => value, convertFromPixel: (_axis, value) => value,
    containPixel: () => true,
  };
  const context = vm.createContext({
    window: { setInterval() {}, echarts: { init: () => chart }, matchMedia: () => element() },
    document: { createElement: element },
    ResizeObserver: class { observe() {} }, MutationObserver: class { observe() {} },
    getComputedStyle: () => ({ getPropertyValue: () => "" }),
  });
  vm.runInContext(readFileSync(resolve(__dirname, "../bratan/bratan_ai/static/usage.js"), "utf8"), context);
  const points = context.cumulativeUsage([
    [100, 100_000, 100, 10, "text_reported", "z-model"],
    [150, 20_000, null, null, "speech_estimated", "a-model"],
    [200, 200_000, null, null, "text_reported", "a-model"],
    [210, 400, null, null, "unpriced", null],
  ], 0, 300);
  for (const period of ["daily", "monthly"]) {
    const container = element(), plot = element(), reset = element();
    container.id = period + "-chart";
    container.querySelector = (selector) => selector === ".usage-plot" ? plot : reset;
    context.createUsageChart(container)({ from: 0, until: 400, now: 300, limit: 1_000_000, points });
    const [legend, tooltip] = container.children;
    const [, total, visibleTotal, breakdown] = tooltip.children;
    const hover = (time) => plot.listeners.get("pointermove")({ clientX: time, clientY: 100, pointerType: "mouse", buttons: 0 });
    const lines = () => breakdown.children.map(({ children }) => children.map(({ textContent }) => textContent));
    assert.equal(tooltip.children.length, 4, "no token summary");
    hover(160);
    assert.equal(total.textContent, "Total $0.120 · 12%");
    assert.deepEqual(lines(), [["z-model", "$0.100"], ["a-model", "$0.020"], ["Other", "$0.000"]]);
    hover(220);
    assert.equal(total.textContent, "Total $0.320 · 32%" );
    assert.deepEqual(lines(), [["a-model", "$0.220"], ["z-model", "$0.100"], ["Other", "<$0.001"]]);
    assert.deepEqual(legend.children.map(({ textContent }) => textContent), ["Total", "a-model", "z-model", "Other"]);
    legend.children[1].listeners.get("click")();
    hover(220);
    assert.equal(visibleTotal.hidden, false);
    assert.equal(visibleTotal.textContent, "Visible total $0.100 · 10%" );
    assert.deepEqual(lines(), [["z-model", "$0.100"], ["Other", "<$0.001"]]);
  }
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
    configuration: { model_registry: { providers: {
      openai: { label: "OpenAI", synced: true },
      elevenlabs: { label: "ElevenLabs", key: "an ElevenLabs API key", synced: true },
      inworld: { label: "Inworld", key: "an Inworld API key", synced: false },
      gemini: { label: "Google Gemini", key: "a Google key", synced: true, rates: "list prices" },
    } } },
    firstStatus: Promise.resolve(),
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
  assert.equal(prices.textContent, "OpenAI costs use its reported prices, read " + read + " UTC. ElevenLabs uses observed rates; Inworld uses manual tariffs; Google Gemini uses list prices. Holds are excluded from charts.");
  usage.costs = { admin_key: false, synced: null, unpriced: 2 };
  await context.loadUsage();
  assert.equal(prices.textContent, "OpenAI costs use its reported prices. ElevenLabs uses observed rates; Inworld uses manual tariffs; Google Gemini uses list prices. Holds are excluded from charts.");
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

test("what Google answered has its own line and series, and its holds are apart", () => {
  const context = vm.createContext({ window: { setInterval() {} }, providerLabel: (id) => id === "gemini" ? "Google Gemini" : id });
  vm.runInContext(readFileSync(resolve(__dirname, "../bratan/bratan_ai/static/usage.js"), "utf8"), context);
  const lines = context.spendingLines({ text_reported: 300, google_answer_reported: 381, google_answer_reserved: 10_000,
    web_search_reserved: 5_000, google_answer_unpriced: 20_000 });
  assert.deepEqual(Array.from(lines, ({ label, amount, reserved }) => [label, amount, Boolean(reserved)]), [
    ["Google answers", 381, false], ["Text LLM", 300, false],
    ["Google answers · awaiting price", 20_000, true], ["Reserved", 15_000, true]]);
  const receipts = [
    [10, 381, 228, 56, "google_answer_reported", "gemini-3.8-flash", "gemini", "google_answer", "price_list"],
    [11, 10_000, null, null, "google_answer_unpriced", "gemini-3.8-flash", "gemini", "google_answer", null],
    [12, 10_000, null, null, "google_answer_reserved", "gemini-3.8-flash", "gemini", "google_answer", null],
  ];
  const labels = ["model", "component", "provider"].map((group) => {
    const { amount, costs } = context.cumulativeUsage(receipts, 0, 20, group).at(-1);
    assert.equal(amount, 381);
    return Object.keys(costs).map((series) => context.usageSeriesStyle(series).label);
  });
  assert.deepEqual(labels.map((names) => Array.from(names)), [["gemini-3.8-flash"], ["Google answers"], ["Google Gemini"]]);
});

test("web search fees appear separately from model tokens in Usage and thread totals", () => {
  const context = vm.createContext({ window: { setInterval() {} } });
  vm.runInContext(readFileSync(resolve(__dirname, "../bratan/bratan_ai/static/usage.js"), "utf8"), context);
  const points = context.cumulativeUsage([
    [20, 550, 250, 50, "text_reported", "gpt-6-luna"],
    [21, 10_000, null, null, "web_search_reported", "web_search"],
  ], 0, 22);
  assert.deepEqual({ ...points.at(-1).costs }, { "model:gpt-6-luna": 550, "model:web_search": 10_000 });
  assert.equal(context.usageSeriesStyle("model:web_search").label, "web_search");
  const lines = context.spendingLines({ text_reported: 550, web_search_reported: 10_000 });
  assert.equal(lines[0].label, "web_search");
  assert.equal(lines[0].amount, 10_000);
  assert.equal(lines[1].label, "Text LLM");
});


test("metered receipts exclude holds and keep same model IDs from different providers distinct", () => {
  const context = vm.createContext({ window: { setInterval() {} } });
  vm.runInContext(readFileSync(resolve(__dirname, "../bratan/bratan_ai/static/usage.js"), "utf8"), context);
  const receipts = [
    [100, 200, 0, 0, "speech_estimated", "same", "inworld", "tts", "manual"],
    [105, 300, 0, 0, "text_reported", "same", "openai", "llm", "openai_costs"],
    [110, 400, 0, 0, "transcription_estimated", "scribe", "elevenlabs", "stt", "eleven_usage"],
    [120, 10000, 0, 0, "unpriced", "same", "openai", "llm", null],
    [130, 10000, 0, 0, "speech_reserved", "same", "inworld", "tts", null],
  ];
  const total = (group) => context.cumulativeUsage(receipts, 0, 200, group).at(-1);
  assert.equal(total("model").amount, 900);
  assert.deepEqual({...total("model").costs}, {
    "provider-model:inworld:same": 200, "provider-model:openai:same": 300,
    "provider-model:elevenlabs:scribe": 400,
  });
  assert.deepEqual({...total("component").costs}, {"component:tts": 200, "component:llm": 300, "component:stt": 400});
  assert.deepEqual({...total("provider").costs}, {"provider:inworld": 200, "provider:openai": 300, "provider:elevenlabs": 400});
});
