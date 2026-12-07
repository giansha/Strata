// Exercise the real card renderer with and without a parked-conversation slot limit.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

const source = fs.readFileSync(path.join(__dirname, "web", "app.js"), "utf8");
const start = source.indexOf("function renderConvCache(c) {");
const end = source.indexOf("\nfunction renderTotals", start);
assert(start >= 0 && end > start);
const elements = new Map();
function element(id) {
  if (!elements.has(id)) elements.set(id, {hidden: false, style: {}, parentElement: {hidden: false}});
  return elements.get(id);
}
const context = {
  $: element,
  fmt: n => n == null ? "–" : String(n),
  gb: n => n == null ? "–" : String(n / 1073741824),
  facts: (node, rows) => { node.rows = rows; },
  since: () => "just now",
};
vm.runInNewContext(source.slice(start, end), context);
const base = {enabled: true, parked: 2, slots: null, checkpoint_slots: 6, bytes: 536870912,
              budget_mib: 4096, requests: 0, requests_reused: 0, reused_tokens: 0,
              prompt_tokens: 0, parks: 2, restores: 1, evictions: 0, last_event: null};
context.renderConvCache(base);
assert.equal(element("cc-slots-text").textContent, "2");
assert.equal(element("cc-slots-bar").parentElement.hidden, true);
assert(element("cc-facts").rows.some(([label, value]) => label === "Checkpoint slots" && value === "6"));
context.renderConvCache({...base, slots: 5, checkpoint_slots: null});
assert.equal(element("cc-slots-text").textContent, "2 / 5");
assert.equal(element("cc-slots-bar").parentElement.hidden, false);
context.renderConvCache({...base, last_event: "skipped", last_tokens: 9000, last_at: 1, skips: 1});
assert(element("cc-facts").rows.some(([label, value]) => label === "Last switch" && value.startsWith("Could not park 9000 tokens")));
context.renderConvCache({...base, last_event: "restore_failed", last_tokens: 4000, last_at: 1, restore_errors: 1});
assert(element("cc-facts").rows.some(([label, value]) => label === "Last switch" && value.startsWith("Could not restore 4000 tokens")));
console.log("Conversation cache card: OK");
