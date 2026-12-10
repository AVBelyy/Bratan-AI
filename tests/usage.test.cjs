const { test } = require("node:test");
const assert = require("node:assert/strict");
const { readFileSync } = require("node:fs");
const { resolve } = require("node:path");
const vm = require("node:vm");

test("usage inspection selects cumulative spending and available tokens at the hovered time", () => {
  const context = vm.createContext({ window: { setInterval() {} } });
  vm.runInContext(readFileSync(resolve(__dirname, "../bratan/bratan_ai/static/usage.js"), "utf8"), context);
  const { cumulativeUsage, usageIndexAt } = context;
  const receipts = [
    [199, 50, 1000, 100],
    [200, 70, null, null],
    [249, 95, 400, 80],
    [249, 10, 40, 0],
    [270, 80, 600, 20],
  ];
  const points = cumulativeUsage(receipts, 200, 300);
  assert.equal(usageIndexAt(points, 199), -1);
  assert.equal(points[usageIndexAt(points, 248)].amount, 70);
  assert.equal(points[usageIndexAt(points, 248)].input, null);
  const atReceipt = points[usageIndexAt(points, 249)];
  assert.equal(atReceipt.amount, 175);
  assert.equal(atReceipt.input, 440);
  assert.equal(atReceipt.output, 80);
  assert.equal(points[usageIndexAt(points, 300)].amount, 255);
  const monthly = cumulativeUsage(receipts, 100, 300);
  assert.equal(monthly[usageIndexAt(monthly, 249)].input, 1440);
  assert.equal(usageIndexAt([], 250), -1);
});
