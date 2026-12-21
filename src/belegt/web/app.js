// The page's logic. Looks live in style.css, structure in index.html.
//
// Text from documents and models only ever goes into the page with textContent or
// createTextNode, never as HTML, so a passage can't add a script or a link of its own.

"use strict";

// --- Small pieces without the page, tested in tests/web/app.test.js ---

// The passage cut into pieces, with the quoted pieces marked. Each quote is copied word for
// word from the passage (the server checked that), so a plain search finds it.
function quoteSegments(text, quotes) {
  const ranges = [];
  const missing = [];
  for (const quote of quotes) {
    const start = quote ? text.indexOf(quote) : -1;
    if (start < 0) {
      if (quote) missing.push(quote);
      continue;
    }
    ranges.push([start, start + quote.length]);
  }
  ranges.sort((a, b) => a[0] - b[0]);
  const merged = [];
  for (const [start, end] of ranges) {
    const last = merged[merged.length - 1];
    if (last && start <= last[1]) last[1] = Math.max(last[1], end);
    else merged.push([start, end]);
  }
  const segments = [];
  let at = 0;
  for (const [start, end] of merged) {
    if (start > at) segments.push({ text: text.slice(at, start), quote: false });
    segments.push({ text: text.slice(start, end), quote: true });
    at = end;
  }
  if (at < text.length) segments.push({ text: text.slice(at), quote: false });
  return { segments, missing };
}

// One card per passage: two quotes from the same paragraph are marked in the same text.
function groupCitations(citations) {
  const groups = new Map();
  for (const c of citations) {
    if (!groups.has(c.passage_id)) groups.set(c.passage_id, { ...c, quotes: [] });
    groups.get(c.passage_id).quotes.push(c.quote);
  }
  return [...groups.values()];
}

// "Art. 23 Abs. 4 lit. a – Berichtspflichten", "§ 34", "Anhang I"
function placeLabel(section, point, heading) {
  const place = [section, point].filter(Boolean).join(" ");
  return heading ? `${place} – ${heading}` : place;
}

// "2022-12-27" becomes "Fassung vom 27.12.2022". Anything else (the demo's "1") shows nothing.
function versionLabel(version) {
  const date = /^(\d{4})-(\d{2})-(\d{2})$/.exec(version || "");
  return date ? `Fassung vom ${date[3]}.${date[2]}.${date[1]}` : "";
}

// A link from pack.toml is data too: only web addresses may become a link.
function safeLink(url) {
  try {
    const parsed = new URL(url);
    return parsed.protocol === "https:" || parsed.protocol === "http:" ? parsed.href : null;
  } catch {
    return null;
  }
}

// 11.48 becomes "11,5 s"
function secondsLabel(seconds) {
  return `${seconds.toFixed(1).replace(".", ",")} s`;
}

// One friendly sentence per problem. The server's own words go below it, if it sent any.
function errorMessage(status, detail) {
  const text = typeof detail === "string" ? detail : "";
  const sentences = {
    0: "Der Server antwortet nicht. Läuft er noch?",
    400: "Dieses Modell kennt Belegt nicht. Wähl eines aus der Liste.",
    403: "Dieses Modell kostet Geld und ist deshalb gesperrt. Wähl ein freies Modell.",
    409: "Die Mehrfachsuche ist gerade nicht verfügbar. Lade die Seite neu.",
    422: "Die Frage muss zwischen 3 und 500 Zeichen lang sein.",
    503: "Das Modell oder die Suche läuft gerade nicht. Versuch es später noch einmal.",
  };
  return {
    sentence: sentences[status] || `Etwas ist schiefgegangen (Fehler ${status}). Versuch es noch einmal.`,
    detail: status === 422 ? "" : text,
  };
}

// --- The page ---

function updateMultiSearch(available, selectedDocument, option, checkbox) {
  option.hidden = !available || Boolean(selectedDocument);
  if (option.hidden) checkbox.checked = false;
}

function startPage() {
  const $ = (id) => document.getElementById(id);
  const els = {
    form: $("ask-form"),
    question: $("question"),
    examples: $("examples"),
    exampleList: $("example-list"),
    model: $("model"),
    document: $("document"),
    multi: $("multi-search"),
    ask: $("ask-button"),
    stop: $("stop-button"),
    status: $("status-line"),
    result: $("result"),
    seconds: $("waiting-seconds"),
    packTitle: $("pack-title"),
    disclaimer: $("disclaimer"),
  };
  const states = ["empty", "waiting", "answer", "not-found", "stopped", "error"];
  let documents = new Map(); // doc_id -> document from /api/pack
  let controller = null;
  let timer = null;

  function element(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined) node.textContent = text;
    return node;
  }

  function show(state) {
    for (const name of states) $(`state-${name}`).hidden = name !== state;
  }

  function setWaiting(waiting) {
    els.ask.disabled = waiting;
    els.model.disabled = els.document.disabled = els.multi.disabled = waiting;
    els.stop.hidden = !waiting;
    els.question.readOnly = waiting;
    clearInterval(timer);
    if (waiting) {
      els.examples.open = false;
      els.stop.focus();
      const started = Date.now();
      els.seconds.textContent = "0";
      timer = setInterval(() => {
        els.seconds.textContent = String(Math.floor((Date.now() - started) / 1000));
      }, 1000);
    }
  }

  function announce(text) {
    els.status.textContent = text;
  }

  async function getJson(path) {
    const response = await fetch(path);
    if (!response.ok) throw new Error(`${path}: ${response.status}`);
    return response.json();
  }

  async function loadPack() {
    try {
      const pack = await getJson("/api/pack");
      documents = new Map(pack.documents.map((d) => [d.id, d]));
      els.packTitle.textContent = pack.title;
      document.title = `Belegt: ${pack.title}`;
      els.disclaimer.textContent = pack.disclaimer;
      for (const doc of pack.documents) {
        const option = element("option", "", doc.title);
        option.value = doc.id;
        els.document.append(option);
      }
      const syncSelection = () => updateMultiSearch(
        pack.multi_search_available, els.document.value, $("multi-option"), els.multi
      );
      els.document.addEventListener("change", syncSelection);
      syncSelection();
      for (const example of pack.examples || []) {
        const button = element("button", "example-button", example);
        button.type = "button";
        button.addEventListener("click", () => {
          if (controller) return;
          els.question.value = example;
          els.form.requestSubmit();
        });
        const item = element("li", "example-item");
        item.append(button);
        els.exampleList.append(item);
      }
      els.examples.hidden = !(pack.examples || []).length;
    } catch {
      els.disclaimer.textContent = "Die Angaben zu den Dokumenten konnten nicht geladen werden.";
    }
  }

  async function loadModels() {
    try {
      const models = await getJson("/api/models");
      for (const m of models) {
        const option = element("option", "", m.paid ? `${m.name} (kostet Geld, gesperrt)` : m.name);
        option.value = m.name;
        option.disabled = m.paid;
        option.selected = m.default;
        els.model.append(option);
      }
    } catch {
      els.model.append(element("option", "", "Standardmodell"));
      els.model.firstChild.value = "";
    }
  }

  async function fetchPassage(id) {
    try {
      return await getJson(`/api/passages/${encodeURIComponent(id)}`);
    } catch {
      return null; // the card then shows the quote alone
    }
  }

  function proofCard(group, passage) {
    const text = passage ? passage.text : null;
    const heading = passage ? passage.heading : "";
    const card = element("li", "proof");
    const source = element("p", "proof-source");
    source.append(element("span", "proof-law", group.doc_title), " ");
    source.append(element("span", "proof-place", placeLabel(group.section, group.point, heading)));
    card.append(source);

    const body = element("blockquote", "proof-text");
    const { segments, missing } = text === null
      ? { segments: [], missing: group.quotes }
      : quoteSegments(text, group.quotes);
    for (const piece of segments) {
      body.append(piece.quote ? element("mark", "proof-quote", piece.text) : document.createTextNode(piece.text));
    }
    for (const quote of missing) body.append(element("mark", "proof-quote proof-quote-alone", quote));
    card.append(body);

    const meta = element("p", "proof-meta");
    const doc = documents.get(group.doc_id) || {};
    const parts = [versionLabel(doc.version), group.page ? `Seite ${group.page}` : ""].filter(Boolean);
    if (parts.length) meta.append(element("span", "proof-version", parts.join(", ")));
    const link = safeLink(doc.web_url);
    if (link) {
      const a = element("a", "proof-link", "Im Original lesen");
      a.href = link;
      a.rel = "noopener noreferrer";
      a.target = "_blank";
      if (parts.length) meta.append(" · ");
      meta.append(a);
    }
    if (meta.childNodes.length) card.append(meta);
    return card;
  }

  async function showAnswer(answer) {
    const meta = `${answer.model}, ${secondsLabel(answer.seconds)}`;
    if (answer.status === "not_found") {
      $("not-found-question").textContent = `Frage: ${answer.question}`;
      $("not-found-text").textContent = answer.text;
      $("not-found-meta").textContent = meta;
      show("not-found");
      announce("Keine belegte Antwort gefunden.");
      return;
    }
    $("answer-question").textContent = `Frage: ${answer.question}`;
    $("answer-text").textContent = answer.text;
    $("answer-meta").textContent = meta;
    const list = $("proof-list");
    list.replaceChildren();
    const groups = groupCitations(answer.citations);
    const passages = await Promise.all(groups.map((g) => fetchPassage(g.passage_id)));
    groups.forEach((group, i) => list.append(proofCard(group, passages[i])));
    show("answer");
    announce(`Antwort mit ${groups.length} ${groups.length === 1 ? "Beleg" : "Belegen"}.`);
  }

  function showError(status, detail) {
    const message = errorMessage(status, detail);
    $("error-text").textContent = message.sentence;
    $("error-detail").textContent = message.detail;
    $("error-details").hidden = !message.detail;
    $("error-details").open = false;
    show("error");
    announce(message.sentence);
  }

  async function ask(event) {
    event.preventDefault();
    if (controller) return; // one question at a time
    const question = els.question.value.trim();
    if (question.length < 3 || question.length > 500) {
      showError(422, "");
      return;
    }
    controller = new AbortController();
    const body = { question };
    if (els.model.value) body.model = els.model.value;
    if (els.document.value) body.doc_ids = [els.document.value];
    else if (els.multi.checked) body.multi_search = true;
    setWaiting(true);
    show("waiting");
    announce("Die Frage ist unterwegs.");
    try {
      const response = await fetch("/api/ask", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
        signal: controller.signal,
      });
      if (!response.ok) {
        const detail = await response.json().then((j) => j.detail, () => "");
        showError(response.status, detail);
      } else {
        await showAnswer(await response.json());
      }
    } catch (error) {
      if (error.name === "AbortError") {
        show("stopped");
        announce("Gestoppt.");
      } else {
        showError(0, "");
      }
    } finally {
      controller = null;
      setWaiting(false);
      els.result.focus();
    }
  }

  els.form.addEventListener("submit", ask);
  els.stop.addEventListener("click", () => controller && controller.abort());
  els.question.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
      event.preventDefault();
      if (!els.ask.disabled) els.form.requestSubmit();
    }
  });

  show("empty");
  loadPack();
  loadModels();
}

if (typeof module !== "undefined") {
  module.exports = { quoteSegments, groupCitations, placeLabel, versionLabel, safeLink, secondsLabel, errorMessage, updateMultiSearch };
} else {
  startPage();
}
