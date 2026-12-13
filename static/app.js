const MAX_CHARS = 500;

const editor = document.getElementById("textEditor");
const backdrop = document.getElementById("backdrop");
const charCounter = document.getElementById("charCounter");
const charProgress = document.getElementById("charProgress");
// const checkBtn = document.getElementById("checkBtn");
const clearBtn = document.getElementById("clearBtn");
const statusText = document.getElementById("statusText");

const inlinePopover = document.getElementById("inlinePopover");
const popWord = document.getElementById("popWord");
const popType = document.getElementById("popType");
const popSuggestions = document.getElementById("popSuggestions");
const closePopoverBtn = document.getElementById("closePopoverBtn");

const corpusSearch = document.getElementById("corpusSearch");
const corpusSort = document.getElementById("corpusSort");
const corpusBody = document.getElementById("corpusBody");
const corpusStats = document.getElementById("corpusStats");

let currentErrors = [];
let checkTimer = null;

function escapeHtml(str) {
  return str
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function updateCounter() {
  const len = editor.value.length;
  charCounter.textContent = `${len} / ${MAX_CHARS}`;
  const pct = Math.min(100, (len / MAX_CHARS) * 100);
  charProgress.style.width = `${pct}%`;
  charProgress.style.background = len >= 450 ? "#d97706" : "#2563eb";
}

function syncScroll() {
  backdrop.scrollTop = editor.scrollTop;
  backdrop.scrollLeft = editor.scrollLeft;
}

function renderBackdrop(text, errors) {
  if (!errors.length) {
    backdrop.innerHTML = escapeHtml(text);
    return;
  }

  let html = "";
  let cursor = 0;

  for (const err of errors) {
    if (err.start < cursor) continue;
    html += escapeHtml(text.slice(cursor, err.start));
    const cls = err.type === "non-word" ? "err-nonword" : "err-realword";
    html += `<mark class="${cls}">${escapeHtml(text.slice(err.start, err.end))}</mark>`;
    cursor = err.end;
  }
  html += escapeHtml(text.slice(cursor));
  backdrop.innerHTML = html;
}

function showInlinePopover(err) {
  popWord.textContent = `"${err.word}"`;
  popType.textContent = err.type === "non-word" ? "Non-word" : "Real-word";
  popSuggestions.innerHTML = "";

  if (!err.suggestions || !err.suggestions.length) {
    popSuggestions.innerHTML = `<span class="hint">No suggestions within edit distance 2.</span>`;
  } else {
    for (const sug of err.suggestions) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "suggestion-chip";
      btn.innerHTML = `
        <span>${escapeHtml(sug.word)}</span>
        <span class="ed-pill">ED: ${sug.edit_distance}</span>
      `;
      btn.addEventListener("click", () => applySuggestion(err, sug.word));
      popSuggestions.appendChild(btn);
    }
  }

  inlinePopover.classList.remove("hidden");
}

function applySuggestion(err, replacement) {
  const currentText = editor.value;
  const updated =
    currentText.slice(0, err.start) + replacement + currentText.slice(err.end);

  if (updated.length > MAX_CHARS) {
    statusText.textContent = "Cannot apply suggestion: exceeds 500-character limit.";
    return;
  }

  editor.value = updated;
  inlinePopover.classList.add("hidden");
  updateCounter();
  runSpellCheck();
}

function updateStatus(errors, hasText) {
  if (!hasText) {
    statusText.textContent = "Ready. Type text above or click Check Spelling.";
    return;
  }
  if (errors.length === 0) {
    statusText.textContent = "No spelling or context issues found.";
  } else if (errors.length === 1) {
    statusText.textContent = "Found 1 potential issue. Click the highlighted word to see suggestions.";
  } else {
    statusText.textContent = `Found ${errors.length} potential issues. Click any highlighted word to see suggestions.`;
  }
}

async function runSpellCheck() {
  updateCounter();
  const text = editor.value;

  if (!text.trim()) {
    currentErrors = [];
    renderBackdrop(text, []);
    updateStatus([], false);
    return;
  }

  const res = await fetch("/api/check", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ text }),
  });

  if (!res.ok) return;
  const data = await res.json();
  currentErrors = data.errors || [];
  renderBackdrop(text, currentErrors);
  updateStatus(currentErrors, true);
}

async function loadCorpus() {
  const q = encodeURIComponent(corpusSearch.value.trim());
  const order = encodeURIComponent(corpusSort.value);
  const res = await fetch(`/api/corpus?q=${q}&order=${order}`);
  if (!res.ok) return;

  const data = await res.json();
  corpusStats.textContent = `${data.filtered_count.toLocaleString()} / ${data.total_unique.toLocaleString()} unique words`;

  if (!data.words.length) {
    corpusBody.innerHTML = `<tr><td colspan="2" class="hint">No matching words.</td></tr>`;
    return;
  }

  const visible = data.words.slice(0, 300);
  corpusBody.innerHTML = visible
    .map(
      (item) => `
      <tr>
        <td>${escapeHtml(item.word)}</td>
        <td>${item.count}</td>
      </tr>
    `
    )
    .join("");
}

// Open inline popover when clicking a highlighted word inside the textarea
editor.addEventListener("click", () => {
  const pos = editor.selectionStart;
  const hit = currentErrors.find((e) => pos >= e.start && pos <= e.end);
  if (hit) {
    showInlinePopover(hit);
  } else {
    inlinePopover.classList.add("hidden");
  }
});

editor.addEventListener("input", () => {
  inlinePopover.classList.add("hidden");
  updateCounter();
  clearTimeout(checkTimer);
  checkTimer = setTimeout(runSpellCheck, 250);
});

editor.addEventListener("scroll", syncScroll);
// checkBtn.addEventListener("click", runSpellCheck);

clearBtn.addEventListener("click", () => {
  editor.value = "";
  currentErrors = [];
  inlinePopover.classList.add("hidden");
  updateCounter();
  renderBackdrop("", []);
  updateStatus([], false);
});

closePopoverBtn.addEventListener("click", () => {
  inlinePopover.classList.add("hidden");
});

corpusSearch.addEventListener("input", loadCorpus);
corpusSort.addEventListener("change", loadCorpus);

// Initialize
updateCounter();
loadCorpus();