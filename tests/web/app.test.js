// The page's logic without a browser: node --test tests/web/
// tests/test_web.py runs this too, so `uv run pytest` covers it.

const test = require("node:test");
const assert = require("node:assert/strict");
const page = require("../../src/belegt/web/app.js");

const TEXT = "Fahrräder gehören in den Keller. Im Stiegenhaus dürfen sie nicht stehen.";

test("the quote is marked inside its passage", () => {
  const { segments, missing } = page.quoteSegments(TEXT, ["Im Stiegenhaus dürfen sie nicht stehen."]);
  assert.deepEqual(segments, [
    { text: "Fahrräder gehören in den Keller. ", quote: false },
    { text: "Im Stiegenhaus dürfen sie nicht stehen.", quote: true },
  ]);
  assert.deepEqual(missing, []);
});

test("two quotes that overlap become one mark, and the pieces add up to the text", () => {
  const { segments } = page.quoteSegments(TEXT, ["in den Keller. Im", "Keller. Im Stiegenhaus"]);
  assert.equal(segments.map((s) => s.text).join(""), TEXT);
  assert.deepEqual(segments.filter((s) => s.quote).map((s) => s.text), ["in den Keller. Im Stiegenhaus"]);
});

test("a quote that isn't in the text is kept apart, never forced into it", () => {
  const { segments, missing } = page.quoteSegments(TEXT, ["Hunde sind erlaubt.", ""]);
  assert.deepEqual(segments, [{ text: TEXT, quote: false }]);
  assert.deepEqual(missing, ["Hunde sind erlaubt."]);
});

test("quotes from the same passage share one card, in the order they came", () => {
  const c = (id, quote) => ({ passage_id: id, doc_id: "d", doc_title: "D", section: "Art. 1", point: "", page: null, quote });
  const groups = page.groupCitations([c("a", "eins"), c("b", "zwei"), c("a", "drei")]);
  assert.deepEqual(groups.map((g) => [g.passage_id, g.quotes]), [["a", ["eins", "drei"]], ["b", ["zwei"]]]);
});

test("place, version, seconds", () => {
  assert.equal(page.placeLabel("Art. 23", "Abs. 4 lit. a"), "Art. 23 Abs. 4 lit. a");
  assert.equal(page.placeLabel("§ 34", ""), "§ 34");
  assert.equal(page.placeLabel("Art. 23", "Abs. 4", "Berichtspflichten"), "Art. 23 Abs. 4 – Berichtspflichten");
  assert.equal(page.versionLabel("2022-12-27"), "Fassung vom 27.12.2022");
  assert.equal(page.versionLabel("1"), "");
  assert.equal(page.versionLabel(undefined), "");
  assert.equal(page.secondsLabel(11.48), "11,5 s");
});

test("only web addresses become links", () => {
  assert.equal(page.safeLink("https://eur-lex.europa.eu/x?a=1"), "https://eur-lex.europa.eu/x?a=1");
  assert.equal(page.safeLink("javascript:alert(1)"), null);
  assert.equal(page.safeLink("data:text/html,x"), null);
  assert.equal(page.safeLink(undefined), null);
  assert.equal(page.safeLink("kein link"), null);
});

test("every problem gets one friendly sentence, and the server's words only if they are text", () => {
  assert.match(page.errorMessage(503, "qwen-4b: nothing answers").sentence, /läuft gerade nicht/);
  assert.equal(page.errorMessage(503, "qwen-4b: nothing answers").detail, "qwen-4b: nothing answers");
  assert.match(page.errorMessage(0, "").sentence, /Server antwortet nicht/);
  assert.match(page.errorMessage(403, "paid").sentence, /gesperrt/);
  assert.equal(page.errorMessage(422, [{ msg: "too short" }]).detail, "");
  assert.equal(page.errorMessage(500, { any: "thing" }).detail, "");
  assert.match(page.errorMessage(500, "").sentence, /Fehler 500/);
});

test("selecting a single document clears multi-search until explicitly enabled again", () => {
  const option = { hidden: true };
  const checkbox = { checked: true };
  page.updateMultiSearch(true, "", option, checkbox);
  assert.equal(option.hidden, false);
  assert.equal(checkbox.checked, true);
  page.updateMultiSearch(true, "dora", option, checkbox);
  assert.equal(option.hidden, true);
  assert.equal(checkbox.checked, false);
  page.updateMultiSearch(true, "", option, checkbox);
  assert.equal(option.hidden, false);
  assert.equal(checkbox.checked, false);
  checkbox.checked = true;
  page.updateMultiSearch(false, "", option, checkbox);
  assert.equal(option.hidden, true);
  assert.equal(checkbox.checked, false);
});
