"use strict";

// HTML stays disabled: only the parser's own escaped Markdown markup and the colors of JSON reach the DOM.
const markdownRenderer = globalThis.markdownit({ html: false, breaks: true, linkify: true, highlight: colorJson });
const defaultLinkValidation = markdownRenderer.validateLink.bind(markdownRenderer);
markdownRenderer.validateLink = (url) => {
  if (!defaultLinkValidation(url)) return false;
  try {
    return ["https:", "http:", "mailto:"].includes(new URL(url, "https://bratan.invalid/").protocol);
  } catch {
    return false;
  }
};

markdownRenderer.renderer.rules.link_open = (tokens, index, options, env, renderer) => {
  tokens[index].attrSet("target", "_blank");
  tokens[index].attrSet("rel", "noopener noreferrer");
  return renderer.renderToken(tokens, index, options);
};
// Model-generated image URLs must not trigger automatic network requests.
markdownRenderer.renderer.rules.image = (tokens, index) =>
  markdownRenderer.utils.escapeHtml(tokens[index].content);

for (const rule of ["th_open", "td_open"]) {
  markdownRenderer.renderer.rules[rule] = (tokens, index, options, env, renderer) => {
    const token = tokens[index];
    const alignment = token.attrGet("style")?.replace("text-align:", "");
    if (["left", "center", "right"].includes(alignment)) token.attrSet("class", "md-align-" + alignment);
    token.attrs = token.attrs?.filter(([name]) => name !== "style") ?? null;
    return renderer.renderToken(tokens, index, options);
  };
}

// A fenced block of JSON, named so or not. An empty answer leaves the block to the parser.
function colorJson(source, language) {
  if (!/^json/i.test(language) && typeof BratanDebug.parse(source) !== "object") return "";
  return BratanDebug.tokens(null, source).map(({ text, kind }) => {
    const safe = markdownRenderer.utils.escapeHtml(text);
    return kind ? '<span class="debug-token-' + kind + '">' + safe + "</span>" : safe;
  }).join("");
}

function renderMarkdown(target, text) {
  target.classList.add("markdown-body");
  target.innerHTML = markdownRenderer.render(text);
}
