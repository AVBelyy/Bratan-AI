const { test } = require("node:test");
const assert = require("node:assert/strict");
const { readFileSync } = require("node:fs");
const { resolve } = require("node:path");
const vm = require("node:vm");

const staticDir = resolve(__dirname, "../bratan/bratan_ai/static");
const context = vm.createContext({ URL });
vm.runInContext(readFileSync(resolve(staticDir, "vendor/markdown-it-15.0.3.min.js"), "utf8"), context);
for (const file of ["markdown.js", "debug.js"]) vm.runInContext(readFileSync(resolve(staticDir, file), "utf8"), context);

function html(text) {
  const target = { classList: { add() {} } };
  context.renderMarkdown(target, text);
  return target.innerHTML;
}

test("formats prose, nested lists, inline code, block quotes and fenced code", () => {
  const result = html("## Status\n\n**Ready** and *available*, `sensor.example`.\n\n" +
    "- One\n  - Nested\n- Two\n\n> Saved reading\n\n```python\nprint('<ok>')\n```\n");
  assert.match(result, /<h2>Status<\/h2>/);
  assert.match(result, /<strong>Ready<\/strong>/);
  assert.match(result, /<em>available<\/em>/);
  assert.match(result, /<code>sensor.example<\/code>/);
  assert.match(result, /<ul>[\s\S]*<ul>/);
  assert.match(result, /<blockquote>/);
  assert.match(result, /<pre><code class="language-python">print\('&lt;ok&gt;'\)/);
});

test("a block of JSON has the colors of the dashboard, named so or not, and stays text", () => {
  const json = '{\n  "<b>": [1, null, "</code><script>"]\n}';
  const escaped = json.replaceAll("<", "&lt;").replaceAll(">", "&gt;").replaceAll('"', "&quot;");
  for (const name of ["json", "JSONC", ""]) {
    const result = html("```" + name + "\n" + json + "\n```\n");
    assert.deepEqual([...result.matchAll(/<span class="debug-token-(\w+)">([^<]*)<\/span>/g)].map(([, ...found]) => found), [
      ["key", "&quot;&lt;b&gt;&quot;:"], ["number", "1"], ["literal", "null"], ["string", "&quot;&lt;/code&gt;&lt;script&gt;&quot;"]]);
    assert.equal(result.replace(/<\/?span[^>]*>/g, ""), "<pre><code" + (name && ' class="language-' + name + '"') + ">" + escaped + "\n</code></pre>\n");
  }
  assert.match(html('```json\n{"half": 1'), /<span class="debug-token-key">/);  // While it is being written.
  assert.doesNotMatch(html('```\nlamp: "on", 5\n```\n\n```yaml\nlamp: true\n```\n'), /<span/);
});

test("renders table alignment without inline styles blocked by the dashboard CSP", () => {
  const result = html("| Sensor | Value |\n| :-- | --: |\n| Example | 3 |\n");
  assert.match(result, /<table>/);
  assert.match(result, /<th class="md-align-right">Value/);
  assert.match(result, /<td class="md-align-right">3/);
  assert.doesNotMatch(result, /style=/);
});

test("links open separately and accept ordinary web URLs, relative paths and mailto", () => {
  const result = html("[Web](https://example.com/?a=1&b=2) [Room](/dashboard/room) " +
    "[Mail](mailto:hello@example.com) https://example.org");
  assert.match(result, /href="https:\/\/example.com\/\?a=1&amp;b=2"/);
  assert.match(result, /href="\/dashboard\/room"/);
  assert.match(result, /href="mailto:hello@example.com"/);
  assert.equal((result.match(/target="_blank" rel="noopener noreferrer"/g) || []).length, 4);
});

test("raw HTML and model-generated image URLs cannot create active elements or fetch images", () => {
  const result = html('<script>alert(1)</script>\n<img src="https://example.com/pixel" onerror="alert(1)">\n' +
    '<iframe src="https://example.com"></iframe>\n' +
    '![<img src=x onerror=alert(1)>](https://example.com/private-pixel)');
  assert.doesNotMatch(result, /<(script|img|iframe)\b/i);
  assert.match(result, /&lt;script&gt;/);
  assert.doesNotMatch(result, /private-pixel/);
});

test("rejects executable URL schemes, including entity disguises", () => {
  for (const url of ["javascript:alert(1)", "jav&#x61;script:alert(1)", "vbscript:msgbox(1)",
    "data:text/html;base64,PHNjcmlwdD4=", "file:///etc/passwd", "ftp://example.com/file",
    "JaVaScRiPt:alert(1)"]) {
    assert.doesNotMatch(html(`[link](${url})`), /<a\b/, url);
  }
});

test("control characters and percent-encoded scheme text never become executable links", () => {
  for (const url of ["java&#x09;script:alert(1)", "java\u0000script:alert(1)",
    "javascript%3Aalert(1)"]) {
    for (const [, href] of html(`[link](${url})`).matchAll(/href="([^"]*)"/g)) {
      assert.ok(["http:", "https:", "mailto:"].includes(new URL(href, "https://bratan.invalid/").protocol));
    }
  }
});

test("streaming reparses the original Markdown when emphasis and code fences arrive in pieces", () => {
  let text = "";
  for (const delta of ["**Hel", "lo**\n\n```", "python\nprint(1)", "\n```\n"]) {
    text += delta;
    assert.doesNotThrow(() => html(text));
  }
  const result = html(text);
  assert.match(result, /<strong>Hello<\/strong>/);
  assert.match(result, /<pre><code class="language-python">print\(1\)/);
});
