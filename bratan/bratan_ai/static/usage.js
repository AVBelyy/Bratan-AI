"use strict";

const usageMoney = new Intl.NumberFormat("en-US", {
  style: "currency", currency: "USD", maximumFractionDigits: 3,
});
const usagePercent = new Intl.NumberFormat("en-US", {
  style: "percent", maximumFractionDigits: 1,
});
const usageTime = new Intl.DateTimeFormat("en-GB", {
  month: "short", day: "numeric", hour: "2-digit", minute: "2-digit", second: "2-digit",
  hourCycle: "h23", timeZone: "UTC",
});
const usageCents = new Intl.NumberFormat("en-US", {
  minimumFractionDigits: 1, maximumFractionDigits: 1,
});

function formatUsageCost(amount) {
  return amount > 0 && amount < 500 ? "<$0.001" : usageMoney.format(amount / 1e6);
}

function formatUsagePercent(fraction) {
  return fraction > 0 && fraction < 0.0005 ? "<0.1%" : usagePercent.format(fraction);
}

function formatCents(amount) {
  return amount > 0 && amount < 500 ? "<0.1¢" : usageCents.format(amount / 10_000) + "¢";
}

// Spending by category for each conversation: what was spent, largest first,
// then what is held. A reserved amount is held for a call that has not reported its usage yet;
// a pending one for a call that OpenAI has not priced yet. Neither is spent.
function spendingLines(summary = {}) {
  const sum = (...names) => names.reduce((total, name) => total + (summary[name] ?? 0), 0);
  return [
    { label: "Audio LLM", amount: sum("live_reported", "live_estimated") },
    { label: "TTS", amount: sum("speech_reported", "speech_estimated") },
    { label: "STT", amount: sum("transcription_reported", "transcription_estimated") },
    { label: "Text LLM", amount: sum("text_reported") },
    { label: "Reserved", reserved: true,
      amount: sum("live_reserved", "speech_reserved", "text_reserved", "transcription_reserved") },
    { label: "Awaiting OpenAI prices", reserved: true, pending: true, amount: sum("unpriced") },
    { label: "Legacy Live reserves", reserved: true, amount: sum("legacy_live_reserved") },
  ].filter((line) => line.amount).sort((left, right) =>
    Boolean(left.reserved) - Boolean(right.reserved) || right.amount - left.amount);
}

const usageSeries = [
  { name: "STT", color: "#1685ad" },
  { name: "LLM", color: "#8664c5" },
  { name: "TTS", color: "#c67917" },
  { name: "Other", color: "#7b8794" },
];
const usageSeriesByCategory = new Map([
  ["transcription_reported", "STT"], ["transcription_estimated", "STT"],
  ["text_reported", "LLM"], ["live_reported", "LLM"], ["live_estimated", "LLM"],
  ["speech_reported", "TTS"], ["speech_estimated", "TTS"],
]);

function cumulativeUsage(receipts, from, now) {
  const points = [];
  const costs = Object.fromEntries(usageSeries.map(({ name }) => [name, 0]));
  let amount = 0, input = null, output = null;
  for (const [time, cost, inputTokens, outputTokens, category] of receipts) {
    if (time < from || time > now) continue;
    amount += cost;
    costs[usageSeriesByCategory.get(category) ?? "Other"] += cost;
    if (inputTokens !== null) input = (input ?? 0) + inputTokens;
    if (outputTokens !== null) output = (output ?? 0) + outputTokens;
    const point = { time, amount, costs: { ...costs }, input, output };
    if (points.at(-1)?.time === time) points[points.length - 1] = point;
    else points.push(point);
  }
  return points;
}

function usageIndexAt(points, time) {
  let low = 0, high = points.length;
  while (low < high) {
    const middle = Math.floor((low + high) / 2);
    if (points[middle].time <= time) low = middle + 1;
    else high = middle;
  }
  return low - 1;
}

let usageChartLibrary;
const usageCharts = new Map();
const usageChartGrid = { left: 69, right: 51, top: 10, bottom: 29, outerBoundsMode: "none" };
const usageXAxis = { xAxisIndex: 0 };
const usageZoom = { type: "dataZoom", dataZoomId: "usage-range" };

function loadUsageChartLibrary() {
  usageChartLibrary ??= new Promise((resolve, reject) => {
    const script = document.createElement("script");
    script.src = el("spending").dataset.chartLibrary;
    script.onload = () => resolve();
    script.onerror = () => {
      script.remove();
      reject(new Error("The usage charts could not be loaded."));
    };
    document.head.append(script);
  }).catch((error) => {
    usageChartLibrary = undefined;
    throw error;
  });
  return usageChartLibrary;
}

function createUsageChart(container) {
  const plot = container.querySelector(".usage-plot");
  const reset = container.querySelector("button");
  const chart = window.echarts.init(plot);
  const legend = document.createElement("div");
  legend.className = "usage-legend";
  legend.setAttribute("role", "group");
  legend.setAttribute("aria-label", container.id === "daily-chart" ? "Daily cost categories" : "Monthly cost categories");
  container.append(legend);
  const visible = new Set(usageSeries.map(({ name }) => name));
  const tip = document.createElement("div");
  tip.className = "usage-tooltip";
  tip.id = container.id + "-tooltip";
  tip.setAttribute("role", "tooltip");
  tip.hidden = true;
  const stamp = document.createElement("strong");
  const spending = document.createElement("div");
  const visibleSpending = document.createElement("div");
  const breakdown = document.createElement("div");
  breakdown.className = "usage-tooltip-categories";
  const tokens = document.createElement("div");
  tokens.className = "usage-tooltip-tokens";
  tip.append(stamp, spending, visibleSpending, breakdown, tokens);
  container.append(tip);

  let period;
  let inspected;
  let selecting = false;

  const rows = usageSeries.map(({ name, color }) => {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "usage-swatch";
    button.style.setProperty("--series-color", color);
    button.textContent = name;
    button.setAttribute("aria-pressed", "true");
    if (name === "Other") button.title = "Includes reservations and calls awaiting OpenAI prices";
    button.addEventListener("click", () => {
      if (visible.has(name)) visible.delete(name);
      else visible.add(name);
      button.setAttribute("aria-pressed", String(visible.has(name)));
      chart.dispatchAction({ type: "legendToggleSelect", name });
      hideInspection();
    });
    legend.append(button);

    const row = document.createElement("div");
    const label = document.createElement("span");
    label.className = "usage-swatch";
    label.style.setProperty("--series-color", color);
    label.textContent = name;
    const value = document.createElement("span");
    row.append(label, value);
    breakdown.append(row);
    return { name, button, row, value };
  });
  const totalKey = document.createElement("span");
  totalKey.className = "usage-total-key";
  totalKey.textContent = "Total";
  legend.append(totalKey);

  chart.setOption({
    animation: false,
    useUTC: true,
    grid: usageChartGrid,
    xAxis: { type: "time", axisPointer: { show: true, label: { show: false }, snap: false } },
    yAxis: [
      { type: "value", min: 0, axisLabel: { formatter: (value) => formatUsageCost(value) } },
      { type: "value", min: 0, position: "right", splitLine: { show: false },
        axisLabel: { formatter: (value) => formatUsagePercent(value / 100) } },
    ],
    legend: { show: false, data: usageSeries.map(({ name }) => name) },
    axisPointer: { triggerOn: "none" },
    dataZoom: [{
      id: usageZoom.dataZoomId, type: "inside", xAxisIndex: 0, filterMode: "none",
      minValueSpan: 1000, moveOnMouseMove: false, zoomOnMouseWheel: "ctrl",
    }],
    // ECharts mounts its selection tool through the toolbox. Keep its icons off-plot,
    // as HA does, so drag selection is ready without a separate mode button.
    toolbox: {
      left: Number.MAX_SAFE_INTEGER, iconStyle: { opacity: 0 },
      feature: { dataZoom: { yAxisIndex: false, filterMode: "none", showTitle: false } },
    },
    series: [...usageSeries.map(({ name, color }) => ({
      id: name, name, type: "line", stack: "cost", step: "end", showSymbol: false, silent: true,
      lineStyle: { width: 0 }, areaStyle: { color, opacity: 0.66 },
    })), {
      id: "limit", type: "line", silent: true,
      markLine: { silent: true, symbol: "none", label: { show: false }, data: [] },
    }, {
      id: "total", type: "line", step: "end", showSymbol: false, silent: true, z: 6,
      lineStyle: { width: 2.5, type: "dashed" },
    }],
  });

  function hideInspection() {
    if (inspected === undefined) return;
    inspected = undefined;
    tip.hidden = true;
    plot.removeAttribute("aria-describedby");
    chart.dispatchAction({ type: "updateAxisPointer", currTrigger: "leave" });
  }

  function showInspection(time) {
    const x = chart.convertToPixel(usageXAxis, time);
    const y = plot.clientHeight / 2;
    if (time > period.now || !chart.containPixel({ gridIndex: 0 }, [x, y])) {
      hideInspection();
      return;
    }
    const { limit, points } = period;
    const { amount, costs, input, output } = points[usageIndexAt(points, time)] ??
      { amount: 0, costs: {}, input: null, output: null };
    let visibleAmount = 0;
    let filtered = false;
    for (const { name, button, row, value } of rows) {
      row.hidden = button.hidden || !visible.has(name);
      filtered ||= !button.hidden && row.hidden;
      if (row.hidden) continue;
      const cost = costs[name] ?? 0;
      visibleAmount += cost;
      value.textContent = formatUsageCost(cost);
    }
    const formatSpending = (cost) => formatUsageCost(cost) +
      (limit ? " · " + formatUsagePercent(cost / limit) : " · $0 limit");
    stamp.textContent = usageTime.format(time) + " UTC";
    spending.textContent = "Total " + formatSpending(amount);
    visibleSpending.hidden = !filtered;
    visibleSpending.textContent = filtered ? "Visible total " + formatSpending(visibleAmount) : "";
    tokens.hidden = input === null && output === null;
    tokens.textContent = "Total tokens · Input " + (input?.toLocaleString("en-US") ?? "—") +
      " · Output " + (output?.toLocaleString("en-US") ?? "—");
    tip.hidden = false;
    const beside = x + tip.offsetWidth + 10 <= plot.clientWidth ? x + 10 : x - tip.offsetWidth - 10;
    tip.style.left = Math.max(0, beside) + "px";
    tip.style.top = plot.offsetTop + usageChartGrid.top + "px";
    plot.setAttribute("aria-describedby", tip.id);
    inspected = time;
    chart.dispatchAction({ type: "updateAxisPointer", x, y });
  }

  function inspectPointer(event) {
    const bounds = plot.getBoundingClientRect();
    const pixel = [event.clientX - bounds.left, event.clientY - bounds.top];
    if (chart.containPixel({ gridIndex: 0 }, pixel)) {
      showInspection(Math.round(chart.convertFromPixel(usageXAxis, pixel[0])));
    } else {
      hideInspection();
    }
  }

  function visibleRange() {
    const first = Math.ceil(chart.convertFromPixel(usageXAxis, usageChartGrid.left));
    const last = Math.floor(chart.convertFromPixel(usageXAxis, plot.clientWidth - usageChartGrid.right));
    return [Math.max(period.from, first), Math.min(period.now, last)];
  }

  plot.addEventListener("pointerdown", (event) => {
    hideInspection();
    const mouse = event.pointerType === "mouse" || event.pointerType === "pen";
    if (selecting === mouse) return;
    selecting = mouse;
    chart.dispatchAction({ type: "takeGlobalCursor", key: "dataZoomSelect", dataZoomSelectActive: selecting });
  }, { capture: true });
  plot.addEventListener("pointermove", (event) => {
    if (event.pointerType === "mouse" && !event.buttons) inspectPointer(event);
  });
  plot.addEventListener("click", inspectPointer);
  plot.addEventListener("pointerleave", hideInspection);
  plot.addEventListener("focus", () => {
    if (plot.matches(":focus-visible")) showInspection(visibleRange()[1]);
  });
  plot.addEventListener("blur", hideInspection);
  plot.addEventListener("keydown", (event) => {
    const [first, last] = visibleRange();
    const current = inspected ?? last;
    const { points } = period;
    let next;
    if (event.key === "ArrowLeft") next = points[usageIndexAt(points, current - 1)]?.time ?? first;
    else if (event.key === "ArrowRight") next = points[usageIndexAt(points, current) + 1]?.time ?? last;
    else if (event.key === "Home") next = first;
    else if (event.key === "End") next = last;
    else if (event.key === "Escape") hideInspection();
    else return;
    event.preventDefault();
    if (next !== undefined) showInspection(Math.max(first, Math.min(last, next)));
  });

  chart.on("datazoom", (event) => {
    const { start, end, startValue, endValue } = event.batch?.[0] ?? event;
    reset.hidden = (start === 0 && end === 100) ||
      (startValue <= period.from && endValue >= period.until);
    hideInspection();
  });

  reset.addEventListener("click", () => {
    plot.focus({ preventScroll: true });
    chart.dispatchAction({ ...usageZoom, start: 0, end: 100 });
  });

  new ResizeObserver(() => {
    if (!plot.clientWidth) return;
    chart.resize();
    hideInspection();
  }).observe(plot);

  function applyTheme() {
    const style = getComputedStyle(plot);
    const muted = style.getPropertyValue("--muted").trim();
    const ink = style.getPropertyValue("--ink").trim();
    const line = style.getPropertyValue("--line").trim();
    const accent = style.getPropertyValue("--accent").trim();
    const axis = {
      axisLabel: { color: muted, hideOverlap: true },
      axisLine: { show: true, lineStyle: { color: line } },
      axisTick: { show: false },
      splitLine: { show: true, lineStyle: { color: line } },
    };
    chart.setOption({
      textStyle: { fontFamily: style.fontFamily, fontSize: 12 },
      xAxis: { ...axis, axisPointer: { lineStyle: { color: accent, type: "dashed" } } },
      yAxis: [axis, { ...axis, splitLine: { show: false } }],
      toolbox: { feature: { dataZoom: { brushStyle: { color: accent, opacity: 0.2 } } } },
      series: [
        { id: "limit", markLine: { lineStyle: { color: muted } } },
        { id: "total", lineStyle: { color: ink } },
      ],
    });
  }

  new MutationObserver(applyTheme).observe(document.documentElement, { attributeFilter: ["style", "data-ha-theme"] });
  window.matchMedia("(prefers-color-scheme: dark)").addEventListener("change", applyTheme);
  applyTheme();

  return function update(next) {
    const selected = inspected;
    const newPeriod = period && period.from !== next.from;
    period = next;
    const { from, until, now, limit, points } = period;
    const latest = points.at(-1);
    const total = latest?.amount ?? 0;
    // Use the same steps on both axes. Leave room above the cap if it was lowered below spending.
    const base = limit || Math.max(40_000, Math.ceil(total / 40_000) * 40_000);
    const step = Math.max(1, Math.ceil(total / (2 * base)));
    const interval = base * step / 4;
    const ticks = Math.max(4, Math.ceil(total / interval));
    const series = rows.map(({ name, button }) => {
      const cost = latest?.costs[name] ?? 0;
      button.hidden = cost === 0;
      return { id: name, data: cost ? [[from, 0], ...points.map(({ time, costs }) => [time, costs[name]]), [now, cost]] : [] };
    });
    chart.setOption({
      xAxis: { min: from, max: until },
      yAxis: [
        { max: ticks * interval, interval },
        { show: Boolean(limit), max: ticks * step * 25, interval: step * 25 },
      ],
      series: [...series,
        { id: "limit", markLine: { data: limit ? [{ yAxis: limit }] : [] } },
        { id: "total", data: [[from, 0], ...points.map(({ time, amount }) => [time, amount]), [now, total]] },
      ],
    });
    // Keep an open zoom through live updates. Reset only when the UTC day or month rolls over.
    if (newPeriod) chart.dispatchAction({ ...usageZoom, start: 0, end: 100 });
    else if (selected !== undefined) showInspection(selected);
  };
}

function renderUsage(period, { start, end, limit }, asOf, receipts) {
  const from = Date.parse(start);
  const until = Date.parse(end);
  const now = Math.min(until, asOf);
  const points = cumulativeUsage(receipts, from, now);
  const total = points.at(-1)?.amount ?? 0;
  const fraction = limit ? total / limit : 0;
  const remaining = limit - total;
  el(period + "-remaining").textContent = !limit ? "Paused" :
    remaining > 0 ? formatUsageCost(remaining) + " left" : "Limit reached";
  const reset = new Date(until);
  const time = reset.toLocaleTimeString(undefined, { hour: "numeric", minute: "2-digit", timeZoneName: "short" });
  const date = period === "daily" ? "" : reset.toLocaleDateString(undefined, { month: "short", day: "numeric" }) + " ";
  el(period + "-reset").textContent = "Resets " + date + "at " + time;
  el(period + "-reset").title = reset.toISOString();

  const container = el(period + "-chart");
  if (!usageCharts.has(period)) usageCharts.set(period, createUsageChart(container));
  container.querySelector(".usage-plot").setAttribute("aria-label",
    (period === "daily" ? "Daily" : "Monthly") + " cumulative total and costs by category, UTC. " +
    (limit ? formatUsagePercent(fraction) + " of the limit used." : "The limit is zero dollars."));
  usageCharts.get(period)({ from, until, now, limit, points });
}

let usageRequest;
const usageLimits = {};
let editingLimit;

function editLimit(period) {
  editingLimit = period;
  el("limit-title").textContent = "Edit " + period + " limit";
  el("limit-amount").value = (usageLimits[period] / 1e6).toFixed(2);
  showStatus("limit");
  el("limit-dialog").showModal();
}

async function saveLimit(event) {
  event.preventDefault();
  const button = event.submitter;
  const dialog = el("limit-dialog");
  const cancel = el("limit-cancel");
  button.disabled = cancel.disabled = true;
  try {
    await post("settings", { [editingLimit]: el("limit-amount").value });
    dialog.close();
    if (usageRequest) await usageRequest.catch(() => {});
    await loadUsage().catch((error) => showStatus("spending", error.message));
  } catch (error) {
    showStatus("limit", error.message);
  } finally {
    button.disabled = cancel.disabled = false;
  }
}

function loadUsage() {
  usageRequest ??= Promise.all([api("usage").then((response) => response.json()), loadUsageChartLibrary()])
    .then(([{ as_of, daily, monthly, receipts, costs }]) => {
      const synced = costs?.synced;
      el("spending-prices").textContent = "Costs are based on OpenAI's prices" +
        (synced ? ", read " + usageTime.format(new Date(synced)) + " UTC." : ".");
      const asOf = Date.parse(as_of);
      const dated = receipts.map(([created, ...values]) => [Date.parse(created), ...values]);
      renderUsage("daily", daily, asOf, dated);
      renderUsage("monthly", monthly, asOf, dated);
      usageLimits.daily = daily.limit;
      usageLimits.monthly = monthly.limit;
      for (const button of document.querySelectorAll("[data-limit]")) button.disabled = false;
      showStatus("spending");
    }).finally(() => { usageRequest = null; });
  return usageRequest;
}

window.setInterval(() => {
  if (!document.hidden && !el("spending").hidden) {
    loadUsage().catch((error) => showStatus("spending", error.message));
  }
}, 30_000);
