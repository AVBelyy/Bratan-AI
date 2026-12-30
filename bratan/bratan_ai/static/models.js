"use strict";

let modelDraft = {};
let modelPriceControls = [], modelProblems = [], modelChoices = [];
const savedMoney = new Intl.NumberFormat("en-US", { style: "currency", currency: "USD" });
const modelLists = {};  // The values and names that each route of them told, once it told any.
// Any other price was read from its provider's usage analytics.
const sourceLabels = {
  openai_costs: "Costs API", manual: "Manual tariff", legacy_configured: "Previous configured tariff",
  price_list: "List price", key_spending: "From the key's spending",
  openrouter: "OpenRouter's list price",
};
const componentLabels = {
  stt: "STT", tts: "TTS", llm: "Text LLM", web_search: "Web search", audio_llm: "Audio LLM",
  google_answer: "Google answers", selection: "Prompt selection",
};
const choiceLabels = { default: "Provider default", inherit: "Use Text LLM setting", general: "General", us: "US" };
const speechProvider = (provider) => configuration?.model_registry?.providers[provider];
const providerLabel = (provider) => speechProvider(provider)?.label || provider;
const billingPlan = (provider) => configuration.settings[speechProvider(provider)?.plan?.key];
const modelNode = (tag, text, className) => {
  const node = document.createElement(tag);
  if (text) node.textContent = text;
  if (className) node.className = className;
  return node;
};

function modelRates(provider, component, model) {
  const rates = configuration.costs?.providers?.[provider]?.prices || [];
  return selectModelRates(rates, provider, component, model, billingPlan(provider));
}

function selectModelRates(rates, provider, component, model, plan) {
  if (!model) return [];
  const alias = (id) => id.replace(/-\d{4}-\d{2}-\d{2}$/, "");
  const matches = rates.filter((row) => (row.component === component || row.component === "*")
    && (!row.scope || row.scope === plan)
    && (row.model === model || provider === "openai" && alias(row.model) === alias(model)));
  const billed = matches.some((row) => row.model === model) ? model :
    [...matches].sort((a, b) => b.observed.localeCompare(a.observed))[0]?.model;
  const kinds = new Map();
  const order = {manual: 0, legacy_configured: 2};
  for (const row of matches.filter((row) => row.model === billed)
    .sort((a, b) => (order[a.source] ?? 1) - (order[b.source] ?? 1)
      || Number(a.component === "*") - Number(b.component === "*"))) {
    if (!kinds.has(row.kind)) kinds.set(row.kind, row);
  }
  return [...kinds.values()];
}

function effectiveModel(key) {
  const model = modelDraft[key]?.trim();
  return model === "inherit" && key === "web_search_model" ? modelDraft.model?.trim() : model;
}

// Fill in a field's choices, such as a provider's voices, once they are known. Until then, and if it
// is not among them, the chosen one is shown by its id.
function listChoices({ list, select }) {
  modelLists[list] ??= api(list).then((response) => response.json())
    .then((data) => data.values || []).catch(() => []);
  modelLists[list].then((values) => {
    if (!values.length) delete modelLists[list];  // Try again once a key is saved.
    if (!values.length || select.children.length > 1) return;
    const chosen = select.value, listed = values.some(({ id }) => id === chosen);
    select.replaceChildren(...(listed ? [] : [option(chosen, chosen)]),
      ...values.map(({ id, label }) => option(id, label)));
    select.value = chosen;
    select.dispatchEvent(new Event("input", { bubbles: true }));  // A folded fallback names it too.
  });
}

const cacheTime = (minutes) => minutes < 60 ? minutes + " min" : minutes / 60 + " h";

// A time to keep the prompt cache and what it saves a month: "3 h ($0.28)". 0 is Auto, which saves
// what the time it takes now does.
function cacheChoice(minutes) {
  const { monthly, auto } = configuration.cache_savings;
  const name = minutes ? cacheTime(minutes) : "Auto";
  if (!monthly) return name;
  const amount = savedMoney.format(monthly[minutes || auto] / 1e6);
  return name + " (" + (/[1-9]/.test(amount) ? amount : "$0") + ")";
}

function cacheNote() {
  const { days, needs, monthly, auto } = configuration.cache_savings;
  const now = cacheTime(auto);
  if (monthly) {
    return "In brackets: estimated savings a month, from the last " + days + " days. Auto takes the " +
      "shortest time that saves nearly the most, now " + now + ".";
  }
  const missing = needs ? needs + " more pause" + (needs === 1 ? "" : "s") + " of 30+ minutes between requests"
    : "this model's prices";
  return "Needs " + missing + " to estimate savings. Until then Auto keeps it " + now + ".";
}

function buildModelField(field) {
  const { key, label, help, kind, choices, min, max, step, list } = field;
  const row = modelNode("div", "", "setting-row");
  const caption = modelNode("label", label);
  caption.htmlFor = "model-" + key;
  const cache = key === "prompt_cache_minutes";
  if (help || cache) caption.append(modelNode("small", help || cacheNote()));
  const input = modelNode(kind === "choice" || cache || list ? "select" : "input");
  input.id = caption.htmlFor;
  if (kind === "choice") {
    for (const value of choices) input.append(option(value, choiceLabels[value] || value));
  } else if (cache) {
    for (const minutes of choices) input.append(option(minutes, cacheChoice(minutes)));
  } else if (list) {
    input.append(option(modelDraft[key], modelDraft[key]));
    modelChoices.push({ list, select: input });
  } else if (kind === "number") {
    input.type = "number";
    input.min = min; input.max = max; input.step = step;
  } else if (kind === "flag") {
    input.type = "checkbox";
    input.checked = modelDraft[key] === true;
  } else {
    input.type = "text"; input.maxLength = key === "reply_voice" ? 64 : 200;
    input.autocomplete = "off"; input.spellcheck = false;
  }
  if (kind !== "flag") {
    input.required = true;
    input.value = modelDraft[key] ?? "";
  }
  input.addEventListener("input", () => {
    modelDraft[key] = kind === "flag" ? input.checked :
      kind === "number" ? Number(input.value) : input.value;
  });
  input.addEventListener("change", updateModelCards);
  row.append(caption, input);
  return row;
}

// Who stands behind a route's provider with these settings, if anyone. It may be the same one.
function fallbackProvider({ fallback }, provider, values) {
  if (fallback?.always_for?.includes(provider)) return provider;
  const chosen = values[fallback?.selector];
  return chosen === "none" ? undefined : chosen;
}

// A provider paused after it refused its key, account, model, voice or tariff.
function modelHealthText(health, route, provider) {
  const clock = (seconds) => new Date(seconds * 1000).toLocaleTimeString([], {
    hour: "2-digit", minute: "2-digit",
  });
  const { settings, speech_health: paused } = configuration;
  const behind = settings[route.selector] === provider && fallbackProvider(route, provider, settings);
  return "Error at " + clock(health.at) + ": " + (health.message || health.code) +
    (behind && !paused?.[behind] ? " Calls use " + providerLabel(behind) + " until " + clock(health.until) +
      " or until these settings change." : "");
}

// What keeps a chosen provider from serving calls, if anything does.
function providerProblem(route, provider) {
  if (!route.adapters[provider] && !route.fallback?.adapters[provider]) return "";  // None is chosen.
  const { key } = speechProvider(provider), health = configuration.speech_health?.[provider];
  if (route.selector && key && !configuration.demo && !configuration.speech_keys?.[provider]) {
    return "Add " + key + " in Settings → Providers.";
  }
  return health ? modelHealthText(health, route, provider) : "";
}

function problemLine(route, provider) {
  const line = modelNode("p", "", "model-health");
  modelProblems.push({ line, route, provider });
  return line;
}

// A call this route's speech left without an answer: such calls have no chat to show them in.
function callFailureText(failure) {
  const time = new Date(failure.at * 1000).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
  return "Failed " + failure.side + " call at " + time + ": " + (failure.summary || failure.reason);
}

function rateText(provider, model, rates, component) {
  if (!rates.length) return provider === "openai"
    ? "Awaiting reported prices · holds count toward limits"
    : configuration.model_registry.routes[component].fallback &&
      !configuration.costs?.providers?.[provider]?.awaited
      ? "No tariff · not used until it has one" : "No price yet · holds count toward limits";
  const billed = rates[0].model;
  const amount = provider === "openai" ? priceSummary(billed, rates)
    : Object.entries(configuration.model_registry.meters).map(([kind, { amount, unit }]) => {
      const rate = rates.find((row) => row.kind === kind);
      return rate && priceMoney.format(rate.micro_usd * amount / 1e6) + " / " + unit;
    }).filter(Boolean).join(" · ");
  const sources = new Set(rates.map(({ source }) => sourceLabels[source] || "Observed analytics"));
  return amount + " · " + [...sources].sort().join(" and ") + (billed !== model ? " (" + billed + ")" : "");
}

// Keys, prices and paused providers change while the cards are shown, and what is being typed in
// them must stay.
function updateModelCards() {
  modelChoices.forEach(listChoices);
  for (const { line, route, provider } of modelProblems) {
    line.textContent = providerProblem(route, provider);
    line.hidden = !line.textContent;
  }
  for (const { provider, component, modelKey, status, meters } of modelPriceControls) {
    const model = effectiveModel(modelKey);
    const rates = modelRates(provider, component, model);
    status.textContent = rateText(provider, model, rates, component);
    if (rates.length && !(rates[0].source in sourceLabels) &&
        Date.now() - Date.parse(rates[0].observed) > 31 * 86400000) {
      status.textContent += " · No recent billed data";
    }
    status.title = rates[0]?.observed ? "Rate observed or entered: " + rates[0].observed : "";
    for (const { kind, amount, input, clear } of meters) {
      const rate = rates.find((row) => row.kind === kind);
      if (input.dataset.model !== model) {
        input.dataset.model = model || "";
        input.value = rate ? String(Number((rate.micro_usd * amount / 1e6).toFixed(4))) : "";
      }
      clear.hidden = !speechProvider(provider).synced || rate?.source !== "manual";
    }
  }
}

function rateControls(component, provider, adapter) {
  const box = modelNode("div", "", "model-rate");
  const status = modelNode("p", "", "muted");
  box.append(status);
  const { synced, pricing_url: pricing } = speechProvider(provider);
  const meters = (adapter.meters || []).map((kind) => {
    const { amount, unit } = configuration.model_registry.meters[kind];
    const label = modelNode("label", "USD / " + unit);
    const input = modelNode("input");
    input.type = "number"; input.min = "0"; input.max = "10000"; input.step = "0.0001";
    input.setAttribute("aria-label", "USD / " + unit);
    label.append(input);
    const save = modelNode("button", synced ? "Override" : "Set tariff");
    save.type = "button";
    const clear = modelNode("button", "Use automatic");
    clear.type = "button";
    async function changeRate(reset) {
      if (!reset && (!input.value || !input.checkValidity())) {
        showStatus("model", "Enter a valid tariff first."); return;
      }
      save.disabled = clear.disabled = true;
      try {
        const result = await post("provider-prices/" + provider, {
          component, kind, model: effectiveModel(adapter.model),
          ...(reset ? { clear: true } : { amount: input.value }),
        });
        configuration.costs = await result.json();
        delete configuration.speech_health?.[provider];  // Calls try it again.
        delete input.dataset.model;
        showPrices(configuration.costs);
        showStatus("model", "Tariff saved.");
      } catch (error) { showStatus("model", error.message); }
      finally { save.disabled = clear.disabled = false; }
    }
    save.addEventListener("click", () => changeRate(false));
    clear.addEventListener("click", () => changeRate(true));
    const row = modelNode("div", "", "model-rate-edit");
    row.append(label, save, clear);
    box.append(row);
    return { kind, amount, input, clear };
  });
  modelPriceControls.push({ provider, component, modelKey: adapter.model, status, meters });
  if (meters.length && pricing) {
    const link = modelNode("a", "Official pricing ↗");
    link.href = pricing;
    link.target = "_blank"; link.rel = "noopener noreferrer";
    box.append(link);
  }
  return box;
}

function providerSelect(id, label, help, choices, chosen, choose) {
  const row = modelNode("div", "", "setting-row");
  const caption = modelNode("label", label);
  if (help) caption.append(modelNode("small", help));
  const select = modelNode("select");
  select.id = caption.htmlFor = id;
  select.append(...choices.map(([value, text]) => option(value, text)));
  select.value = chosen;
  select.disabled = !choose || choices.length === 1;
  select.addEventListener("change", () => choose(select.value));
  row.append(caption, select);
  return row;
}

// The choice of who stands behind the provider. The settings of each belong to it, whichever of the
// two it is, so those not shown above are one tap away here.
function fallbackControls(component, route, provider, open) {
  const { selector, adapters, always_for: always, note } = route.fallback;
  const behind = fallbackProvider(route, provider, modelDraft), spare = adapters[behind];
  const fixed = always?.includes(provider);
  const choices = Object.keys(adapters).map((id) =>
    [id, providerLabel(id) + (id === provider && !fixed ? ", once more" : "")]);
  const controls = [providerSelect("fallback-" + component, "Fallback", note, [["none", "None"], ...choices],
    behind || "none", fixed ? null : (value) => {
      modelDraft[selector] = value;
      renderModelCards(component);
    })];
  if (!spare || spare.model === route.adapters[provider].model) return controls;
  const details = modelNode("details", "", "model-fallback"), summary = modelNode("summary");
  const rows = spare.fields.map(buildModelField);
  const named = rows.map((row) => row.children[1])
    .filter(({ type }) => type !== "checkbox" && type !== "number");
  const summarize = () => {
    summary.textContent = [providerLabel(behind) + " settings", ...named.map(({ selectedOptions, value }) =>
      selectedOptions?.[0]?.textContent ?? value)].join(" · ");
  };
  summarize();
  details.dataset.component = component;
  details.open = open;
  details.addEventListener("input", summarize);
  details.append(summary, ...rows, rateControls(component, behind, spare));
  return [...controls, problemLine(route, behind), details];
}

// The settings of a fallback stay open or folded; those of one just chosen for a route are open.
function renderModelCards(chosen) {
  const parent = el("model-cards");
  const expanded = new Set([...parent.querySelectorAll(".model-fallback")]
    .filter((details) => details.open).map((details) => details.dataset.component)).add(chosen);
  modelPriceControls = []; modelProblems = []; modelChoices = [];
  const cards = [];
  for (const [component, route] of Object.entries(configuration.model_registry.routes)) {
    const providers = Object.keys(route.adapters);
    const provider = route.selector ? modelDraft[route.selector] : providers[0];
    const adapter = route.adapters[provider];
    const card = modelNode("article", "", "panel model-card");
    const heading = modelNode("div", "", "heading-row");
    heading.append(modelNode("h3", route.label));
    card.append(heading);
    if (route.note) card.append(modelNode("p", route.note, "muted"));
    const none = route.optional ? [["none", "None"]] : [];
    card.append(providerSelect("provider-" + component, "Provider", "",
      [...none, ...providers.map((id) => [id, providerLabel(id)])], provider, (value) => {
        modelDraft[route.selector] = value;
        renderModelCards();
      }), problemLine(route, provider));
    for (const failure of configuration.call_failures?.[component] || []) {
      card.append(modelNode("p", callFailureText(failure), "model-health"));
    }
    if (adapter) card.append(...adapter.fields.map(buildModelField), rateControls(component, provider, adapter));
    if (route.fallback) card.append(...fallbackControls(component, route, provider, expanded.has(component)));
    cards.push(card);
  }
  parent.replaceChildren(...cards);
  updateModelCards();
}

function renderModelSettings(settings) {
  modelDraft = {};
  for (const route of Object.values(configuration.model_registry.routes)) {
    for (const { selector, adapters } of [route, route.fallback].filter(Boolean)) {
      if (selector) modelDraft[selector] = settings[selector];
      for (const { fields } of Object.values(adapters)) {
        for (const { key } of fields) modelDraft[key] = settings[key];
      }
    }
  }
  renderModelCards();
}

function modelSettingsBody() {
  return Object.fromEntries(Object.entries(modelDraft).map(([key, value]) =>
    [key, typeof value === "string" ? value.trim() : value]));
}

function renderProviderPrices() {
  if (!configuration.model_registry) return;
  const { providers, routes } = configuration.model_registry;
  const components = (id) => Object.keys(routes).filter((name) => routes[name].adapters[id]);
  for (const provider of Object.keys(providers).filter((id) => providers[id].synced)) {
    const entry = configuration.costs?.providers?.[provider] || {};
    const key = provider === "openai" ? configuration.costs.admin_key : configuration.speech_keys?.[provider];
    let message = entry.error ? entry.error + (entry.prices?.length ? " · Last rates retained." : "")
      : entry.synced ? "Last sync: " + priceTime.format(new Date(entry.synced)) + " UTC"
      : !key ? "Add a key to sync prices." : "Waiting for first sync.";
    if (provider !== "openai" && entry.synced && !entry.error) {
      if (!entry.metadata?.observed_models) message += " · No billed " +
        components(provider).map((name) => componentLabels[name]).join(" or ") + " data in the last month.";
      if (entry.metadata?.plan) message += " · Plan: " + entry.metadata.plan;
      for (const field of ["models_status", "subscription_status", "price_status", "check_status"]) {
        if (entry.metadata?.[field]) message += " · " + entry.metadata[field];
      }
    }
    el(provider + "-price-status").textContent = message;
    const button = document.querySelector('[data-price-refresh="' + provider + '"]');
    if (button) button.disabled = !key || configuration.demo;
  }
  for (const provider of Object.keys(providers).filter((id) => providers[id].key)) {
    if (providers[provider].plan) el(provider + "-plan").value = billingPlan(provider);
    const prices = configuration.costs?.providers?.[provider]?.prices || [];
    const models = [...new Set(prices.map((row) => row.model))];
    const rows = components(provider).flatMap((component) => models.map((model) => {
      const rates = modelRates(provider, component, model);
      if (!rates.length) return null;
      return modelNode("div", model + " · " + rateText(provider, model, rates) +
        " · " + rates[0].observed.slice(0, 10), "provider-rate-row");
    })).filter(Boolean);
    el(provider + "-price-list").replaceChildren(...rows);
  }
}

async function syncModelPrices(button) {
  const provider = button.dataset.priceRefresh;
  button.disabled = true;
  try {
    const response = await post("provider-prices/" + provider, { refresh: true });
    configuration.costs = await response.json();
    showPrices(configuration.costs);
    showStatus("secrets", configuration.costs.providers[provider].error || "Price sync completed.");
  } catch (error) { showStatus("secrets", error.message); }
  finally { button.disabled = false; }
}
