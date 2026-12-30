"use strict";

// The parts of a page that the dashboard's scripts use, for tests that run without a browser.
class Element {
  constructor(tag) {
    Object.assign(this, { tag, nodes: [], className: "", hidden: false, open: false, scrollTop: 0, value: "",
      listeners: new Map(), attributes: {}, style: {}, dataset: {} });
    this.classList = {
      add: (...names) => names.forEach((name) => this.classList.toggle(name, true)),
      toggle: (name, on = !this.classes.includes(name)) => {
        this.className = [...this.classes.filter((item) => item !== name), ...(on ? [name] : [])].join(" ");
      },
    };
  }
  get classes() { return this.className.split(" ").filter(Boolean); }
  get children() { return this.nodes.filter((node) => node instanceof Element); }
  get textContent() { return this.nodes.map((node) => node instanceof Element ? node.textContent : node).join(""); }
  set textContent(text) { this.replaceChildren(String(text)); }
  set innerHTML(html) {
    this.replaceChildren();
    this.html = html;  // Not parsed: a test can tell what was written as HTML.
  }
  // An element that a test makes the page itself has `page` set.
  get isConnected() { return Boolean(this.page || this.parent?.isConnected); }
  insert(index, nodes) {
    this.nodes.splice(index, 0, ...nodes);
    for (const node of nodes) if (node instanceof Element) node.parent = this;
  }
  append(...nodes) {
    for (const node of nodes) node.remove?.();
    this.insert(this.nodes.length, nodes);
  }
  prepend(...nodes) { this.insert(0, nodes); }
  before(...nodes) { this.parent?.insert(this.parent.nodes.indexOf(this), nodes); }
  replaceChildren(...nodes) {
    for (const child of this.children) child.remove();
    this.nodes = [];
    this.append(...nodes);
    if (this.tag === "select") this.value = this.children[0]?.value ?? "";  // As in a browser.
  }
  remove() {
    if (this.parent) this.parent.nodes = this.parent.nodes.filter((node) => node !== this);
    this.parent = undefined;
  }
  // A list of single classes, each with at most one of these conditions.
  matches(selector) {
    return selector.split(", ").some((one) => {
      const [, name, condition] = one.match(/^\.([\w-]+)(.*)$/);
      return this.classes.includes(name) && {
        "": true, ":empty": !this.nodes.length, ":not([hidden])": !this.hidden,
        ":has(> .retry)": this.children.some((child) => child.classes.includes("retry")),
      }[condition];
    });
  }
  querySelectorAll(selector) {
    return this.children.flatMap((child) => [...(child.matches(selector) ? [child] : []), ...child.querySelectorAll(selector)]);
  }
  querySelector(selector) { return this.querySelectorAll(selector)[0] ?? null; }
  setAttribute(name, value) { this.attributes[name] = String(value); }
  addEventListener(name, listener) { this.listeners.set(name, [...(this.listeners.get(name) ?? []), listener]); }
  get selectedOptions() {
    return this.tag === "select" ? this.children.filter(({ value }) => value === this.value) : undefined;
  }
  dispatchEvent(event) {
    for (let node = this; node; node = event.bubbles ? node.parent : undefined) {
      for (const listener of node.listeners.get(event.type) ?? []) listener({ target: this });
    }
  }
  dispatch(name) { return Promise.all((this.listeners.get(name) ?? []).map((listener) => listener({ target: this }))); }
  unfold() {  // What a tap on the line of a closed <details> does.
    this.open = true;
    return this.dispatch("toggle");
  }
}

module.exports = { Element };
