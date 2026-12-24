"use strict";

const usageMoney = new Intl.NumberFormat("en-US", {
  style: "currency", currency: "USD", maximumFractionDigits: 3,
});
const usageTooltipMoney = new Intl.NumberFormat("en-US", {
  style: "currency", currency: "USD", minimumFractionDigits: 3, maximumFractionDigits: 3,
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

function formatUsageTooltipCost(amount) {
  return amount > 0 && amount < 500 ? "<$0.001" : usageTooltipMoney.format(amount / 1e6);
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
    { label: "Text LLM", amount: sum("text_reported", "text_estimated") },
    { label: "web_search", amount: sum("web_search_reported") },
    { label: "Google answers", amount: sum("google_answer_reported") },
    { label: "Google Maps (estimated)", amount: sum("maps_estimated") },
    { label: "Reserved", reserved: true,
      amount: sum("live_reserved", "speech_reserved", "text_reserved", "transcription_reserved",
        "web_search_reserved", "google_answer_reserved", "maps_reserved") },
    { label: "web_search · awaiting OpenAI price", reserved: true, pending: true,
      amount: sum("web_search_unpriced") },
    { label: "Google answers · awaiting price", reserved: true, pending: true,
      amount: sum("google_answer_unpriced") },
    { label: "Awaiting OpenAI prices", reserved: true, pending: true, amount: sum("unpriced") },
  ].filter((line) => line.amount).sort((left, right) =>
    Boolean(left.reserved) - Boolean(right.reserved) || right.amount - left.amount);
}

const usageModelPalette = ["#1685ad", "#8664c5", "#c67917", "#258968", "#7c8433", "#a86642", "#626cc7"];
const usageModelColors = new Map();

const usageProviderLabel = (provider) => provider === "google_maps" ? "Google Maps" : providerLabel(provider);
const usageComponentLabels = {stt: "STT", tts: "TTS", llm: "Text LLM", web_search: "Web search", google_answer: "Google answers", audio_llm: "Audio LLM", maps: "Google Maps"};
let usageGroup = "model";
let usageModelCollisions = new Set();

function heldReceipt(row) {
  return row.length >= 9 && (row[4] === "unpriced" || /_(?:reserved|unpriced)$/.test(row[4] || ""));
}

function usageReceiptId(row, group) {
  const [, , , , , model, provider, component] = row;
  if (group === "provider") return provider ? "provider:" + provider : "Other";
  if (group === "component") return component ? "component:" + component : "Other";
  if (!model) return "Other";
  return provider ? "provider-model:" + provider + ":" + model : "model:" + model;
}

function cumulativeUsage(receipts, from, now, group = "model") {
  const points = [];
  const costs = {};
  let amount = 0;
  for (const row of receipts) {
    const [time, cost] = row;
    if (time < from || time > now || heldReceipt(row)) continue;
    const id = usageReceiptId(row, group);
    amount += cost;
    costs[id] = (costs[id] ?? 0) + cost;
    const point = { time, amount, costs: { ...costs } };
    if (points.at(-1)?.time === time) points[points.length - 1] = point;
    else points.push(point);
  }
  return points;
}

function usageSeriesStyle(id) {
  if (id === "Other") return { label: "Other", color: "#7b8794" };
  if (id === "model:web_search" || id.endsWith(":web_search") && id.startsWith("provider-model:"))
    return { label: "web_search", color: "#bf577d" };
  if (!usageModelColors.has(id)) usageModelColors.set(id, usageModelPalette[usageModelColors.size % usageModelPalette.length]);
  const [prefix, ...parts] = id.split(":");
  let label;
  if (prefix === "provider-model") {
    const provider = parts.shift();
    const model = parts.join(":");
    label = usageModelCollisions.has(model) ? model + " · " + usageProviderLabel(provider) : model;
  } else if (prefix === "provider") label = usageProviderLabel(parts[0]);
  else if (prefix === "component") label = usageComponentLabels[parts[0]] || parts.join(":");
  else label = parts.join(":");
  return { label, color: usageModelColors.get(id) };
}

function usageBalance(limit, total) {
  if (!limit) return "Paused";
  const remaining = Math.max(0, limit - total);
  return formatUsageCost(remaining) + " · " + ((remaining / limit) * 100).toFixed(1) + "% left";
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

function usageAxisScale(peak, limit) {
  const target = peak ? peak * 1.1 : limit || 40_000;
  const step = target / 4;
  const unit = 10 ** Math.floor(Math.log10(step));
  const rounding = [1, 2, 2.5, 5].find((size) => size >= step / unit) ?? 10;
  const interval = Math.max(1, unit * rounding);
  const ticks = Math.ceil(target / interval);

  function axis(interval, format) {
    return {
      max: ticks * interval, interval,
      axisLabel: { formatter(value, index) {
        const label = format(value);
        return index > 0 && label === format(Math.max(0, value - interval)) ? "" : label;
      } },
    };
  }

  return [axis(interval, formatUsageCost), {
    show: Boolean(limit), ...axis(limit ? (interval / limit) * 100 : 1, (value) => formatUsagePercent(value / 100)),
  }];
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
  legend.setAttribute("aria-label", container.id === "daily-chart" ? "Daily cost series" : "Monthly cost series");
  container.append(legend);
  const hiddenSeries = new Set();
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
  tip.append(stamp, spending, visibleSpending, breakdown);
  container.append(tip);

  let period;
  let inspected;
  let selecting = false;
  let rows = [];

  function legendButton(id, label, className) {
    const button = document.createElement("button");
    button.type = "button";
    button.className = className;
    button.textContent = label;
    button.setAttribute("aria-pressed", String(!hiddenSeries.has(id)));
    if (id === "Other") button.title = "Includes settled receipts without a known identity";
    button.addEventListener("click", () => {
      if (hiddenSeries.has(id)) hiddenSeries.delete(id);
      else hiddenSeries.add(id);
      button.setAttribute("aria-pressed", String(!hiddenSeries.has(id)));
      updateScale();
      hideInspection();
    });
    return button;
  }

  const totalButton = legendButton("total", "Total", "usage-total-key");
  legend.append(totalButton);

  function createRow(id) {
    const { label, color } = usageSeriesStyle(id);
    const button = legendButton(id, label, "usage-swatch");
    button.style.setProperty("--series-color", color);

    const row = document.createElement("div");
    const swatch = document.createElement("span");
    swatch.className = "usage-swatch";
    swatch.style.setProperty("--series-color", color);
    swatch.textContent = label;
    const value = document.createElement("span");
    row.append(swatch, value);
    return { id, color, button, row, value };
  }

  function updateLegend(costs) {
    // Keep Other last and retain the same controls across refreshes when the series are unchanged.
    const ids = Object.keys(costs)
      .filter((id) => id !== "Other" && costs[id])
      .sort((first, second) => usageSeriesStyle(first).label.localeCompare(usageSeriesStyle(second).label, "en-US"));
    if (costs.Other) ids.push("Other");
    if (ids.length === rows.length && ids.every((id, index) => rows[index].id === id)) return;
    const previous = new Map(rows.map((row) => [row.id, row]));
    rows = ids.map((id) => previous.get(id) ?? createRow(id));
    legend.replaceChildren(totalButton, ...rows.map(({ button }) => button));
    breakdown.replaceChildren(...rows.map(({ row }) => row));
  }

  chart.setOption({
    animation: false,
    useUTC: true,
    grid: usageChartGrid,
    xAxis: { type: "time", axisPointer: { show: true, label: { show: false }, snap: false } },
    yAxis: [
      { type: "value", min: 0 },
      { type: "value", min: 0, position: "right", splitLine: { show: false } },
    ],
    legend: { show: false },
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
      id: "limit", type: "line", silent: true,
      markLine: { silent: true, symbol: "none", label: { show: false }, data: [] },
    }, {
      id: "total", name: "total", type: "line", step: "end", showSymbol: false, silent: true, z: 6,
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
    const { amount, costs } = points[usageIndexAt(points, time)] ?? { amount: 0, costs: {} };
    const visibleRows = rows.filter(({ id }) => !hiddenSeries.has(id))
      .sort((left, right) => (costs[right.id] ?? 0) - (costs[left.id] ?? 0));
    let visibleAmount = 0;
    for (const { id, value } of visibleRows) {
      const cost = costs[id] ?? 0;
      visibleAmount += cost;
      value.textContent = formatUsageTooltipCost(cost);
    }
    const sortedRows = visibleRows.map(({ row }) => row);
    if (sortedRows.length !== breakdown.children.length ||
        sortedRows.some((row, index) => row !== breakdown.children[index])) {
      breakdown.replaceChildren(...sortedRows);
    }
    const formatSpending = (cost) => formatUsageTooltipCost(cost) +
      (limit ? " · " + formatUsagePercent(cost / limit) : " · $0.000 limit");
    stamp.textContent = usageTime.format(time) + " UTC";
    spending.hidden = hiddenSeries.has("total");
    spending.textContent = "Total " + formatSpending(amount);
    visibleSpending.hidden = visibleRows.length === rows.length && !spending.hidden;
    visibleSpending.textContent = "Visible total " + formatSpending(visibleAmount);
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

  function updateScale() {
    const [first, last] = visibleRange();
    const { points, limit } = period;
    // Cumulative costs peak at the last point in the visible time range.
    const point = first <= last ? points[usageIndexAt(points, last)] : undefined;
    const peak = hiddenSeries.has("total") ? rows.reduce((sum, { id }) =>
      sum + (hiddenSeries.has(id) ? 0 : point?.costs[id] ?? 0), 0) : point?.amount ?? 0;
    const yAxis = usageAxisScale(peak, limit);
    const names = ["total", ...rows.map(({ id }) => id)];
    chart.setOption({
      legend: { data: names, selected: Object.fromEntries(names.map((id) => [id, !hiddenSeries.has(id)])) },
      yAxis,
      series: [{ id: "limit", markLine: { data: limit && limit <= yAxis[0].max ? [{ yAxis: limit }] : [] } }],
    });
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
    updateScale();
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
    const { from, until, now, points } = period;
    const latest = points.at(-1);
    const total = latest?.amount ?? 0;
    updateLegend(latest?.costs ?? {});
    const series = rows.map(({ id, color }) => ({
      id, name: id, type: "line", stack: "cost", step: "end", showSymbol: false, silent: true,
      lineStyle: { width: 0 }, areaStyle: { color, opacity: 0.66 },
      data: [[from, 0], ...points.map(({ time, costs }) => [time, costs[id] ?? 0]), [now, latest.costs[id]]],
    }));
    chart.setOption({
      xAxis: { min: from, max: until },
      series: [...series,
        { id: "limit" },
        { id: "total", data: [[from, 0], ...points.map(({ time, amount }) => [time, amount]), [now, total]] },
      ],
    }, { replaceMerge: ["series"] });
    // Keep an open zoom through live updates. Reset only when the UTC day or month rolls over.
    if (newPeriod) chart.dispatchAction({ ...usageZoom, start: 0, end: 100 });
    else {
      updateScale();
      if (selected !== undefined) showInspection(selected);
    }
  };
}

function renderUsage(period, { start, end, limit }, asOf, receipts) {
  const from = Date.parse(start);
  const until = Date.parse(end);
  const now = Math.min(until, asOf);
  const points = cumulativeUsage(receipts, from, now, usageGroup);
  const total = points.at(-1)?.amount ?? 0;
  const held = receipts.filter((row) => row[0] >= from && row[0] <= now && heldReceipt(row))
    .reduce((sum, row) => sum + row[1], 0);
  const fraction = limit ? (total + held) / limit : 0;
  el(period + "-remaining").textContent = usageBalance(limit, total + held);
  if (receipts.some((row) => row.length >= 9)) {
    el(period + "-cost-breakdown").textContent = formatUsageCost(total) + " settled"
      + (held ? " · " + formatUsageCost(held) + " held" : "");
  }
  const reset = new Date(until);
  const time = reset.toLocaleTimeString(undefined, { hour: "numeric", minute: "2-digit", timeZoneName: "short" });
  const date = period === "daily" ? "" : reset.toLocaleDateString(undefined, { month: "short", day: "numeric" }) + " ";
  el(period + "-reset").textContent = "Resets " + date + "at " + time;
  el(period + "-reset").title = reset.toISOString();

  const container = el(period + "-chart");
  if (!usageCharts.has(period)) usageCharts.set(period, createUsageChart(container));
  container.querySelector(".usage-plot").setAttribute("aria-label",
    (period === "daily" ? "Daily" : "Monthly") + " cumulative costs by " + usageGroup + ", UTC. " +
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
  // The first status names the providers.
  usageRequest ??= Promise.all([api("usage").then((response) => response.json()), loadUsageChartLibrary(), firstStatus])
    .then(([{ as_of, daily, monthly, receipts, metered_receipts, costs }]) => {
      const synced = costs?.synced;
      const external = Object.values(configuration?.model_registry?.providers || {}).filter(({ key }) => key)
        .map(({ label, synced, rates }) => label + " uses " + (rates || (synced ? "observed rates" : "manual tariffs")));
      el("spending-prices").textContent = "OpenAI costs use its reported prices" +
        (synced ? ", read " + usageTime.format(new Date(synced)) + " UTC" : "") +
        "." + (external.length ? " " + external.join("; ") + "." : "") +
        ((metered_receipts || receipts).some((row) => row[6] === "google_maps")
          ? " Google Maps costs are estimated from local requests." : "") +
        " Holds are excluded from charts.";
      const asOf = Date.parse(as_of);
      const dated = (metered_receipts || receipts).map(([created, ...values]) => [Date.parse(created), ...values]);
      const identities = new Map();
      for (const row of dated) {
        if (!row[5] || !row[6]) continue;
        if (!identities.has(row[5])) identities.set(row[5], new Set());
        identities.get(row[5]).add(row[6]);
      }
      usageModelCollisions = new Set([...identities].filter(([, providers]) => providers.size > 1).map(([model]) => model));
      renderUsage("daily", daily, asOf, dated);
      renderUsage("monthly", monthly, asOf, dated);
      usageLimits.daily = daily.limit;
      usageLimits.monthly = monthly.limit;
      for (const button of document.querySelectorAll("[data-limit]")) button.disabled = false;
      showStatus("spending");
    }).finally(() => { usageRequest = null; });
  return usageRequest;
}

if (typeof document !== "undefined") document.getElementById?.("usage-group")?.addEventListener("change", (event) => {
  usageGroup = event.target.value;
  loadUsage().catch((error) => showStatus("spending", error.message));
});

window.setInterval(() => {
  if (!document.hidden && !el("spending").hidden) {
    loadUsage().catch((error) => showStatus("spending", error.message));
  }
}, 30_000);
