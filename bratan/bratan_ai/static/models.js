"use strict";

let modelDraft = {};
let modelPriceControls = [];
const savedMoney = new Intl.NumberFormat("en-US", { style: "currency", currency: "USD" });
const modelSuggestions = {};  // Each suggestion route's values, loaded once they are found.
// Any other price was read from its provider's usage analytics.
const sourceLabels = {
  openai_costs: "Costs API", manual: "Manual tariff", legacy_configured: "Previous configured tariff",
  price_list: "List price", key_spending: "From the key's spending",
  openrouter: "OpenRouter's list price",
};
const componentLabels = {
  stt: "STT", tts: "TTS", llm: "Text LLM", web_search: "Web search", audio_llm: "Audio LLM",
  google_answer: "Google answers",
};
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

function suggestModelValues(path, list) {
  modelSuggestions[path] ??= api(path).then((response) => response.json())
    .then((data) => data.values || []).catch(() => []);
  modelSuggestions[path].then((values) => {
    if (!values.length) delete modelSuggestions[path];  // Try again once a key is saved.
    list.replaceChildren(...values.map(({ id, label }) => {
      const entry = option(id, label);
      entry.label = label;
      return entry;
    }));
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
  const { key, label, help, kind, choices, min, max, step, suggest } = field;
  const row = modelNode("div", "", "setting-row");
  const caption = modelNode("label", label);
  caption.htmlFor = "model-" + key;
  const cache = key === "prompt_cache_minutes";
  if (help || cache) caption.append(modelNode("small", help || cacheNote()));
  const input = modelNode(kind === "choice" || cache ? "select" : "input");
  input.id = caption.htmlFor;
  if (kind === "choice") {
    for (const value of choices) input.append(option(value, value === "default" ? "Provider default"
      : value === "inherit" ? "Use Text LLM setting" : value));
  } else if (cache) {
    for (const minutes of choices) input.append(option(minutes, cacheChoice(minutes)));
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
  input.addEventListener("change", updateModelPrices);
  row.append(caption, input);
  if (suggest) {
    const list = modelNode("datalist");
    list.id = input.id + "-values";
    input.setAttribute("list", list.id);
    row.append(list);
    suggestModelValues(suggest, list);
  }
  return row;
}

// A provider paused after it refused its key, account, model, voice or tariff.
function modelHealthText(health, route) {
  const clock = (seconds) => new Date(seconds * 1000).toLocaleTimeString([], {
    hour: "2-digit", minute: "2-digit",
  });
  const fallback = route.fallback && configuration.settings[route.fallback.enabled];
  return "Error at " + clock(health.at) + ": " + (health.message || health.code) +
    (fallback ? " Calls use the OpenAI fallback until " + clock(health.until) +
      " or until these settings change." : "");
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
      ? "No tariff · requests use fallback if enabled" : "No price yet · holds count toward limits";
  const billed = rates[0].model;
  const amount = provider === "openai" ? priceSummary(billed, rates)
    : Object.entries(configuration.model_registry.meters).map(([kind, { amount, unit }]) => {
      const rate = rates.find((row) => row.kind === kind);
      return rate && priceMoney.format(rate.micro_usd * amount / 1e6) + " / " + unit;
    }).filter(Boolean).join(" · ");
  const sources = new Set(rates.map(({ source }) => sourceLabels[source] || "Observed analytics"));
  return amount + " · " + [...sources].sort().join(" and ") + (billed !== model ? " (" + billed + ")" : "");
}

function updateModelPrices() {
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
        input.value = rate ? String(Number((rate.micro_usd * amount / 1e6).toFixed(2))) : "";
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
    input.type = "number"; input.min = "0"; input.max = "10000"; input.step = "0.01";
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

function renderModelCards() {
  const parent = el("model-cards");
  const expanded = new Set([...parent.querySelectorAll("details[open]")].map((node) => node.dataset.component));
  modelPriceControls = [];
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
    const row = modelNode("div", "", "setting-row");
    const label = modelNode("label", "Provider");
    const select = modelNode("select");
    select.id = "provider-" + component; label.htmlFor = select.id;
    for (const id of providers) select.append(option(id, providerLabel(id)));
    select.value = provider; select.disabled = providers.length === 1;
    select.addEventListener("change", () => {
      modelDraft[route.selector] = select.value;
      renderModelCards();
    });
    row.append(label, select);
    card.append(row);
    const health = configuration.speech_health?.[provider];
    if (health) card.append(modelNode("p", modelHealthText(health, route), "model-health"));
    for (const failure of configuration.call_failures?.[component] || []) {
      card.append(modelNode("p", callFailureText(failure), "model-health"));
    }
    card.append(...adapter.fields.map(buildModelField), rateControls(component, provider, adapter));
    const fallback = route.fallback;
    if (fallback && !fallback.hide_for?.includes(provider)) {
      const always = fallback.always_for?.includes(provider);
      const details = modelNode("details", "", "model-fallback");
      details.dataset.component = component;
      details.open = expanded.has(component);
      const enabled = always || modelDraft[fallback.enabled];
      details.append(modelNode("summary", "Fallback · " + (enabled ? providerLabel(fallback.provider) : "Off")));
      details.append(modelNode("p", fallback.note, "muted"));
      if (!always) {
        const toggle = modelNode("label", "Enable fallback", "setting-row");
        const check = modelNode("input");
        check.type = "checkbox"; check.checked = enabled;
        check.addEventListener("change", () => {
          modelDraft[fallback.enabled] = check.checked;
          renderModelCards();
        });
        toggle.append(check); details.append(toggle);
      }
      if (enabled) details.append(...fallback.fields.map(buildModelField),
        rateControls(component, fallback.provider, fallback));
      card.append(details);
    }
    cards.push(card);
  }
  parent.replaceChildren(...cards);
  updateModelPrices();
}

function renderModelSettings(settings) {
  modelDraft = {};
  for (const route of Object.values(configuration.model_registry.routes)) {
    if (route.selector) modelDraft[route.selector] = settings[route.selector];
    for (const adapter of [...Object.values(route.adapters), route.fallback].filter(Boolean)) {
      for (const field of adapter.fields) modelDraft[field.key] = settings[field.key];
      if (adapter.enabled) modelDraft[adapter.enabled] = settings[adapter.enabled];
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
