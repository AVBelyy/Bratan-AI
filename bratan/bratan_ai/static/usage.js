"use strict";

const usageDay = 24 * 60 * 60 * 1000;
const usageDate = new Intl.DateTimeFormat("en-US", {
  month: "short", day: "numeric", timeZone: "UTC",
});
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
const usagePlot = { width: 440, height: 220, left: 55, right: 408, top: 16, bottom: 172 };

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

function plotElement(name, attributes, label) {
  const node = document.createElementNS("http://www.w3.org/2000/svg", name);
  for (const [key, value] of Object.entries(attributes)) node.setAttribute(key, value);
  if (label) node.textContent = label;
  return node;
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

function attachUsageInspection(chart, plot, points, { from, until, now, limit, x, y }) {
  const { width, left, right, top, bottom } = usagePlot;
  const cursor = plotElement("line", { class: "usage-cursor", y1: top, y2: bottom, hidden: "" });
  const marker = plotElement("circle", { class: "usage-point", r: 4.5, hidden: "" });
  const hitbox = plotElement("rect", {
    class: "usage-hitbox", x: left, y: top, width: right - left, height: bottom - top,
  });
  plot.append(cursor, marker, hitbox);

  const tip = document.createElement("div");
  tip.className = "usage-tooltip";
  tip.id = chart.id + "-tooltip";
  tip.setAttribute("role", "tooltip");
  tip.hidden = true;
  const stamp = document.createElement("strong");
  const spending = document.createElement("div");
  const tokens = document.createElement("div");
  tokens.className = "usage-tooltip-tokens";
  tip.append(stamp, spending, tokens);

  function show(time) {
    const { amount, input, output } = points[usageIndexAt(points, time)] ?? { amount: 0, input: null, output: null };
    const column = x(time);
    cursor.setAttribute("x1", column);
    cursor.setAttribute("x2", column);
    marker.setAttribute("cx", column);
    marker.setAttribute("cy", y(amount));
    cursor.removeAttribute("hidden");
    marker.removeAttribute("hidden");

    stamp.textContent = usageTime.format(time) + " UTC";
    const fraction = limit ? amount / limit : 0;
    const percent = fraction > 0 && fraction < 0.000001 ? "<0.0001%" : usageExactPercent.format(fraction);
    spending.textContent = usageExactMoney.format(amount / 1e6) + (limit ? " · " + percent : " · $0 limit");
    tokens.hidden = input === null && output === null;
    tokens.textContent = "Tokens · Input " + (input?.toLocaleString("en-US") ?? "—") +
      " · Output " + (output?.toLocaleString("en-US") ?? "—");
    tip.hidden = false;
    const offset = column / width * chart.clientWidth;
    const tipWidth = tip.offsetWidth;
    const beside = offset + tipWidth + 10 <= chart.clientWidth ? offset + 10 : offset - tipWidth - 10;
    tip.style.left = Math.max(0, beside) + "px";
    plot.setAttribute("aria-describedby", tip.id);
    chart.dataset.inspectTime = time;
  }

  function hide() {
    tip.hidden = true;
    cursor.setAttribute("hidden", "");
    marker.setAttribute("hidden", "");
    plot.removeAttribute("aria-describedby");
    delete chart.dataset.inspectTime;
  }

  function inspectPointer(event) {
    const bounds = hitbox.getBoundingClientRect();
    const fraction = (event.clientX - bounds.left) / bounds.width;
    const time = Math.round(from + fraction * (until - from));
    const lastPixel = bounds.left + bounds.width * (now - from) / (until - from);
    if (event.clientX > lastPixel + 4) hide();
    else show(Math.max(from, Math.min(now, time)));
  }
  hitbox.addEventListener("pointermove", inspectPointer);
  hitbox.addEventListener("pointerdown", inspectPointer);
  hitbox.addEventListener("pointerleave", hide);
  plot.addEventListener("focus", () => {
    if (!chart.dataset.inspectTime) show(now);
  });
  plot.addEventListener("blur", hide);
  plot.addEventListener("keydown", (event) => {
    const current = Number(chart.dataset.inspectTime ?? now);
    const index = usageIndexAt(points, current);
    if (event.key === "ArrowLeft") show(points[usageIndexAt(points, current - 1)]?.time ?? from);
    else if (event.key === "ArrowRight") show(points[index + 1]?.time ?? now);
    else if (event.key === "Home") show(from);
    else if (event.key === "End") show(now);
    else if (event.key === "Escape") hide();
    else return;
    event.preventDefault();
  });

  const focused = chart.contains(document.activeElement);
  const selectedTime = Number(chart.dataset.inspectTime);
  delete chart.dataset.inspectTime;
  chart.replaceChildren(plot, tip);
  if (focused) plot.focus({ preventScroll: true });
  if (selectedTime >= from && selectedTime <= now) show(selectedTime);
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

  const { width, height, left, right, top, bottom } = usagePlot;
  const x = (time) => (left + (right - left) * (time - from) / (until - from)).toFixed(2);
  const y = (amount) => {
    const share = limit ? Math.min(1, amount / limit) : Number(amount > 0);
    return (bottom - (bottom - top) * share).toFixed(2);
  };
  const daily = period === "daily";
  const plot = plotElement("svg", {
    class: "usage-plot", viewBox: `0 0 ${width} ${height}`, role: "img", tabindex: 0,
    "aria-label": (daily ? "Daily" : "Monthly") + " cumulative estimated spending, UTC. " +
      (limit ? usagePercent.format(fraction) + " of the limit used." : "The limit is zero dollars."),
  });

  for (const percent of [0, 25, 50, 75, 100]) {
    const row = bottom - (bottom - top) * percent / 100;
    plot.append(
      plotElement("line", {
        x1: left, x2: right, y1: row, y2: row,
        class: percent === 100 ? "usage-cap" : "usage-gridline",
      }),
      plotElement("text", { x: left - 7, y: row, "text-anchor": "end", dy: ".35em" }, percent + "%"),
    );
  }
  const ticks = daily ?
    [0, 6, 12, 18, 24].map((hour) => [from + hour * usageDay / 24, String(hour).padStart(2, "0") + ":00"]) :
    [from, from + 7 * usageDay, from + 14 * usageDay, from + 21 * usageDay, until]
      .map((time) => [time, usageDate.format(time)]);
  for (const [time, label] of ticks) {
    const column = x(time);
    plot.append(
      plotElement("line", {
        x1: column, x2: column, y1: bottom, y2: bottom + 5, class: "usage-gridline",
      }),
      plotElement("text", { x: column, y: bottom + 20, "text-anchor": "middle" }, label),
    );
  }
  plot.append(plotElement("text", { x: (left + right) / 2, y: bottom + 41, "text-anchor": "middle" },
    daily ? usageDate.format(from) + " · UTC" : "UTC"));

  const columns = new Map();
  for (const { time, amount } of points) {
    const column = x(time);
    columns.set(Math.floor(column), "H" + column + "V" + y(amount));
  }
  plot.append(
    plotElement("path", {
      d: ["M" + left + " " + bottom, ...columns.values(), "H" + x(now)].join(" "), class: "usage-step",
    }),
    plotElement("circle", { cx: x(now), cy: y(total), r: 3.5, class: "usage-point" }),
  );
  attachUsageInspection(el(period + "-chart"), plot, points, { from, until, now, limit, x, y });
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
  usageRequest ??= api("usage").then((response) => response.json())
    .then(({ as_of, daily, monthly, receipts, daily_breakdown, monthly_breakdown, costs }) => {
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
