"use strict";

const usageMoney = new Intl.NumberFormat("en-US", {
  style: "currency", currency: "USD", maximumFractionDigits: 2,
});
const usagePercent = new Intl.NumberFormat("en-US", {
  style: "percent", maximumFractionDigits: 2,
});
const usageExactMoney = new Intl.NumberFormat("en-US", {
  style: "currency", currency: "USD", maximumFractionDigits: 6,
});
const usageExactPercent = new Intl.NumberFormat("en-US", {
  style: "percent", maximumFractionDigits: 4,
});
const usageTime = new Intl.DateTimeFormat("en-GB", {
  month: "short", day: "numeric", hour: "2-digit", minute: "2-digit", second: "2-digit",
  hourCycle: "h23", timeZone: "UTC",
});
const usageCents = new Intl.NumberFormat("en-US", {
  minimumFractionDigits: 1, maximumFractionDigits: 1,
});

function formatUsageCost(amount) {
  return amount > 0 && amount < 5_000 ? "<$0.01" : usageMoney.format(amount / 1e6);
}

function formatCents(amount) {
  return amount > 0 && amount < 500 ? "<0.1¢" : usageCents.format(amount / 10_000) + "¢";
}

// Spending by category, as Usage and each conversation list it: what was spent, largest first,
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

// Where Usage's amounts come from, and what still waits for a price. Calls that OpenAI has not
// priced yet count toward the limits at the amount held for them.
function pricesNote({ admin_key: hasKey, synced, error, unpriced } = {}) {
  const source = !hasKey ? "Costs are OpenAI's prices, read with an Admin key: add one in Settings → OpenAI." :
    error ? "OpenAI's prices could not be refreshed. " + error :
    synced ? "Costs are OpenAI's prices, read " + usageTime.format(new Date(synced)) + " UTC." :
    "Costs are OpenAI's prices.";
  const waiting = !unpriced ? "" : unpriced === 1 ?
    " Until OpenAI prices it, 1 call counts toward the limits at the amount reserved for it." :
    " Until OpenAI prices them, " + unpriced + " calls count toward the limits at the amounts reserved for them.";
  return source + waiting;
}

function cumulativeUsage(receipts, from, now) {
  const points = [];
  let amount = 0, input = null, output = null;
  for (const [time, cost, inputTokens, outputTokens] of receipts) {
    if (time < from) continue;
    amount += cost;
    if (inputTokens !== null) input = (input ?? 0) + inputTokens;
    if (outputTokens !== null) output = (output ?? 0) + outputTokens;
    points.push({ time: Math.min(time, now), amount, input, output });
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
const usageChartGrid = { left: 46, right: 16, top: 10, bottom: 29 };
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
  const tip = document.createElement("div");
  tip.className = "usage-tooltip";
  tip.id = container.id + "-tooltip";
  tip.setAttribute("role", "tooltip");
  tip.hidden = true;
  const stamp = document.createElement("strong");
  const spending = document.createElement("div");
  const tokens = document.createElement("div");
  tokens.className = "usage-tooltip-tokens";
  tip.append(stamp, spending, tokens);
  container.append(tip);

  let period;
  let inspected;
  let selecting = false;

  chart.setOption({
    animation: false,
    useUTC: true,
    grid: usageChartGrid,
    xAxis: { type: "time", axisPointer: { show: true, label: { show: false }, snap: false } },
    yAxis: { type: "value", min: 0, max: 100, interval: 25, axisLabel: { formatter: "{value}%" } },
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
    series: [{
      type: "line", step: "end", showSymbol: false, silent: true,
      markLine: { silent: true, symbol: "none", label: { show: false }, data: [{ yAxis: 100 }] },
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
    const { amount, input, output } = points[usageIndexAt(points, time)] ??
      { amount: 0, input: null, output: null };
    const fraction = limit ? amount / limit : 0;
    const percent = fraction > 0 && fraction < 0.000001 ? "<0.0001%" : usageExactPercent.format(fraction);
    stamp.textContent = usageTime.format(time) + " UTC";
    spending.textContent = usageExactMoney.format(amount / 1e6) + (limit ? " · " + percent : " · $0 limit");
    tokens.hidden = input === null && output === null;
    tokens.textContent = "Tokens · Input " + (input?.toLocaleString("en-US") ?? "—") +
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

  chart.on("datazoom", () => {
    const first = chart.convertFromPixel(usageXAxis, usageChartGrid.left);
    const last = chart.convertFromPixel(usageXAxis, plot.clientWidth - usageChartGrid.right);
    reset.hidden = Math.abs(first - period.from) < 1 && Math.abs(last - period.until) < 1;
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
      yAxis: axis,
      toolbox: { feature: { dataZoom: { brushStyle: { color: accent, opacity: 0.2 } } } },
      series: [{ lineStyle: { color: accent, width: 2 }, markLine: { lineStyle: { color: muted } } }],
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
    const toPercent = (amount) => limit ? Math.min(100, 100 * amount / limit) : 100 * Number(amount > 0);
    const latest = toPercent(points.at(-1)?.amount ?? 0);
    chart.setOption({
      xAxis: { min: from, max: until },
      series: [{
        data: [[from, 0], ...points.map(({ time, amount }) => [time, toPercent(amount)]), [now, latest]],
      }],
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
  const used = fraction > 0 && fraction < 0.0001 ? "<0.01%" : usagePercent.format(fraction);
  el(period + "-cost").textContent = formatUsageCost(total) + " of " + usageMoney.format(limit / 1e6) +
    " used" + (limit ? " · " + used : "");
  const reset = new Date(until);
  const time = reset.toLocaleTimeString(undefined, { hour: "numeric", minute: "2-digit", timeZoneName: "short" });
  const date = period === "daily" ? "" : reset.toLocaleDateString(undefined, { month: "short", day: "numeric" }) + " ";
  el(period + "-reset").textContent = "Resets " + date + "at " + time;
  el(period + "-reset").title = reset.toISOString();

  const container = el(period + "-chart");
  if (!usageCharts.has(period)) usageCharts.set(period, createUsageChart(container));
  container.querySelector(".usage-plot").setAttribute("aria-label",
    (period === "daily" ? "Daily" : "Monthly") + " cumulative estimated spending, UTC. " +
    (limit ? usagePercent.format(fraction) + " of the limit used." : "The limit is zero dollars."));
  usageCharts.get(period)({ from, until, now, limit, points });
}

function renderUsageBreakdown(period, summary = {}) {
  const lines = spendingLines(summary);
  const breakdown = el(period + "-breakdown");
  breakdown.textContent = lines.map(({ label, amount }) =>
    label + " " + formatUsageCost(amount)).join(" · ");
  breakdown.hidden = !lines.length;
  const details = el(period + "-details");
  if (details) details.hidden = !lines.length;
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
    .then(([{ as_of, daily, monthly, receipts, daily_breakdown, monthly_breakdown, costs }]) => {
      el("spending-prices").textContent = costs ? pricesNote(costs) : "";
      el("spending-prices").hidden = !costs;
      const asOf = Date.parse(as_of);
      const dated = receipts.map(([created, ...values]) => [Date.parse(created), ...values]);
      renderUsage("daily", daily, asOf, dated);
      renderUsage("monthly", monthly, asOf, dated);
      renderUsageBreakdown("daily", daily_breakdown);
      renderUsageBreakdown("monthly", monthly_breakdown);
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
