
"use strict";

const tools = {
  classify: {
    title: "News classification", model: "TF-IDF + linear SVM", label: "News excerpt",
    description: "Identify whether a Kannada news excerpt is about entertainment, lifestyle, or sports.",
    action: "Classify text",
    examples: [
      ["Cricket", "ಭಾರತ ಕ್ರಿಕೆಟ್ ತಂಡವು ಅಂತಿಮ ಪಂದ್ಯದಲ್ಲಿ ಗೆದ್ದು ವಿಶ್ವಕಪ್ ಪ್ರಶಸ್ತಿ ಪಡೆಯಿತು."],
      ["Cinema", "ಹೊಸ ಕನ್ನಡ ಸಿನಿಮಾದಲ್ಲಿ ನಟ ಮತ್ತು ನಿರ್ದೇಶಕರು ಒಟ್ಟಿಗೆ ಕೆಲಸ ಮಾಡುತ್ತಿದ್ದಾರೆ."],
      ["Healthy habits", "ಆರೋಗ್ಯಕ್ಕಾಗಿ ಪ್ರತಿದಿನ ವ್ಯಾಯಾಮ ಮಾಡಿ ಮತ್ತು ಪೌಷ್ಟಿಕ ಆಹಾರ ಸೇವಿಸಿ."],
    ],
  },
  neighbors: {
    title: "Word neighbors", model: "Word2Vec", label: "Kannada word",
    description: "Look up a Kannada word and see which words have the most similar vectors.",
    action: "Find neighbors", options: [["skipgram", "Skip-gram"], ["cbow", "CBOW"]], short: true,
    examples: [["Cricket", "ಕ್ರಿಕೆಟ್"], ["Bengaluru", "ಬೆಂಗಳೂರು"], ["January", "ಜನವರಿ"]],
  },
  next: {
    title: "Next-word prediction", model: "Smoothed n-grams", label: "Start of a sentence",
    description: "See which Kannada words the language model predicts next and how much probability it assigns them.",
    action: "Predict next words", options: [["2", "Bigram"], ["1", "Unigram"], ["3", "Trigram"]], short: true,
    examples: [["Karnataka’s capital", "ಕರ್ನಾಟಕದ ರಾಜಧಾನಿ"], ["Indian history", "ಭಾರತದ ಇತಿಹಾಸದಲ್ಲಿ"], ["Kannada literature", "ಕನ್ನಡ ಸಾಹಿತ್ಯದಲ್ಲಿ"]],
  },
  generate: {
    title: "Text generation", model: "Neural language model", label: "Kannada prompt",
    description: "Continue a Kannada prompt with up to 20 words from the trained model.",
    action: "Generate text", short: true,
    examples: [["Karnataka’s capital", "ಕರ್ನಾಟಕದ ರಾಜಧಾನಿ"], ["Indian history", "ಭಾರತದ ಇತಿಹಾಸದಲ್ಲಿ"], ["Kannada literature", "ಕನ್ನಡ ಸಾಹಿತ್ಯದಲ್ಲಿ"]],
  },
  ner: {
    title: "Named entities", model: "Conditional random field", label: "Kannada sentence",
    description: "Highlight people, organizations, and places in a Kannada sentence.",
    action: "Find entities",
    examples: [
      ["Bengaluru visit", "ರಾಮಚಂದ್ರ ಅವರು ಬೆಂಗಳೂರಿನಲ್ಲಿ ಭಾರತೀಯ ವಿಜ್ಞಾನ ಸಂಸ್ಥೆಗೆ ಭೇಟಿ ನೀಡಿದರು."],
      ["Mysuru", "ಮೈಸೂರು ಕರ್ನಾಟಕದ ಪ್ರಮುಖ ನಗರವಾಗಿದೆ."],
    ],
  },
};

const get = (id) => document.getElementById(id);
const tabs = [...document.querySelectorAll("[data-tool]")];
const prompt = get("prompt");
const choice = get("choice");
const form = get("demo-form");
const result = get("result");
const run = get("run");
const meta = get("result-meta");
const percent = (number) => (100 * number).toFixed(2) + "%";
const entityNames = { PER: "Person", LOC: "Place", ORG: "Organization" };
let current = "classify";
let currentRequest;
let stats = {};

function element(tag, className, text) {
  const node = document.createElement(tag);
  node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function kannada(node) {
  node.classList.add("kn");
  node.lang = "kn";
  return node;
}

function message(text, isError = false) {
  result.replaceChildren(element("p", isError ? "message error" : "message", text));
  meta.hidden = true;
}

function metadata(label, value) {
  meta.replaceChildren(element("strong", "", value), document.createTextNode(" " + label));
  meta.hidden = false;
}

function setTool(name) {
  currentRequest?.abort();
  currentRequest = undefined;
  current = name;
  const tool = tools[name];
  tabs.forEach((tab) => tab.setAttribute("aria-pressed", String(tab.dataset.tool === name)));
  get("tool-title").textContent = tool.title;
  get("tool-description").textContent = tool.description;
  get("tool-model").textContent = tool.model;
  get("prompt-label").textContent = tool.label;
  prompt.classList.toggle("textarea-short", Boolean(tool.short));
  prompt.rows = tool.short ? 2 : 3;
  prompt.value = tool.examples[0][1];
  updateCount();
  get("choice-wrap").hidden = !tool.options;
  choice.replaceChildren(...(tool.options || []).map(([value, label]) => new Option(label, value)));
  get("examples").replaceChildren(...tool.examples.map(([label, text]) => {
    const button = element("button", "", label);
    button.type = "button";
    button.addEventListener("click", () => {
      prompt.value = text;
      updateCount();
      runDemo();
    });
    return button;
  }));
  get("result-status").textContent = "";
  run.disabled = false;
  run.textContent = tool.action;
  result.setAttribute("aria-busy", "false");
  message("Run the example or enter your own Kannada text.");
}

function updateCount() {
  get("prompt-count").textContent = prompt.value.length.toLocaleString() + " / 2,000";
}

function showClassification(data) {
  const box = element("div", "prediction");
  box.append(element("small", "", "Predicted category"), element("strong", "", data.label));
  const labels = element("div", "labels");
  for (const label of data.labels) {
    labels.append(element("span", label === data.label ? "label-chip selected" : "label-chip", label));
  }
  result.replaceChildren(box, labels);
  if (stats.testAccuracy != null) metadata("accuracy on the held-out Kannada news set", percent(stats.testAccuracy));
}

function showRanks(data, similarity) {
  const list = element("ol", "rank-list");
  const scale = similarity ? 1 : Math.max(...data.items.map((item) => item[1]));
  data.items.forEach(([word, score], rank) => {
    const item = element("li", "");
    const meter = element("meter", "");
    meter.min = 0;
    meter.max = scale;
    meter.value = Math.max(0, score);
    meter.setAttribute("aria-hidden", "true");
    item.append(element("span", "rank-num", String(rank + 1).padStart(2, "0")),
      kannada(element("span", "rank-word", word)), meter,
      element("span", "rank-value", similarity ? score.toFixed(3) : percent(score)));
    list.append(item);
  });
  result.replaceChildren(list);
  metadata(similarity ? "for each word pair" : "of the entire next-word distribution",
    similarity ? "Cosine similarity" : "Model probability");
}

function showEntities(data) {
  const text = Array.from(data.text);
  const preview = kannada(element("p", "sample-text"));
  const chips = element("div", "entity-chips");
  let end = 0;
  for (const entity of data.entities) {
    preview.append(document.createTextNode(text.slice(end, entity.start).join("")));
    const marked = element("mark", "entity", entity.text);
    marked.dataset.type = entity.type;
    preview.append(marked);
    chips.append(element("span", "label-chip", entityNames[entity.type]));
    end = entity.end;
  }
  preview.append(document.createTextNode(text.slice(end).join("")));
  result.replaceChildren(preview, data.entities.length ? chips : element("p", "message", "No named entities found in this sentence."));
  if (stats.entityF1 != null) metadata("exact-span F1 on the Kannada test set", percent(stats.entityF1));
}

function showGeneration(data) {
  const preview = kannada(element("p", "sample-text"));
  preview.append(element("span", "prompt-part", data.prompt + " "),
    element("span", "generated", data.continuation));
  result.replaceChildren(preview);
  metadata(data.new_words + " generated words · Outputs can lose coherence.", data.model + " ·");
}

function connection(label, kind) {
  get("connection-label").textContent = label;
  get("connection").className = "status " + kind;
}

async function runDemo() {
  if (!form.reportValidity()) return;
  currentRequest?.abort();
  const controller = new AbortController();
  currentRequest = controller;
  const task = current;
  run.disabled = true;
  run.textContent = "Running…";
  get("result-status").textContent = "";
  result.setAttribute("aria-busy", "true");
  message("Running the saved model…");
  try {
    const response = await fetch("/api/run", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ task, text: prompt.value.trim(), model: choice.value }),
      signal: controller.signal,
    });
    const data = await response.json();
    if (controller !== currentRequest) return;
    if (!response.ok) {
      message(data.error, true);
      return;
    }
    if (task === "classify") showClassification(data);
    if (task === "neighbors") showRanks(data, true);
    if (task === "next") showRanks(data, false);
    if (task === "ner") showEntities(data);
    if (task === "generate") showGeneration(data);
    connection("Local models ready", "ready");
    get("result-status").textContent = "Model output";
  } catch (error) {
    if (error.name === "AbortError" || controller !== currentRequest) return;
    connection("Disconnected", "offline");
    message("Could not reach the local demo. Run start.bat, then reopen the page.", true);
  } finally {
    if (controller === currentRequest) {
      run.disabled = false;
      run.textContent = tools[task].action;
      result.setAttribute("aria-busy", "false");
    }
  }
}

tabs.forEach((tab) => tab.addEventListener("click", () => setTool(tab.dataset.tool)));
prompt.addEventListener("input", updateCount);
form.addEventListener("submit", (event) => { event.preventDefault(); runDemo(); });
prompt.addEventListener("keydown", (event) => {
  if (!event.isComposing && (event.ctrlKey || event.metaKey) && event.key === "Enter") {
    event.preventDefault();
    if (!run.disabled) form.requestSubmit();
  }
});

setTool("classify");
fetch("/api/info")
  .then((response) => {
    if (!response.ok) throw new Error("Unavailable");
    return response.json();
  })
  .then((info) => {
    stats = info;
    connection(info.available ? "Local models ready" : "Model files missing", info.available ? "ready" : "offline");
    get("corpus-tokens").textContent = info.corpusTokens.toLocaleString();
    get("corpus-sentences").textContent = info.corpusSentences.toLocaleString();
    if (info.available && !currentRequest && current === "classify" && prompt.value === tools.classify.examples[0][1]) runDemo();
  })
  .catch(() => connection("Disconnected", "offline"));
