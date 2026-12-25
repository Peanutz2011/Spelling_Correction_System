const editor = document.getElementById("textEditor");
const backdrop = document.getElementById("backdrop");
const statusText = document.getElementById("statusText");

const inlinePopover = document.getElementById("inlinePopover");
const popWord = document.getElementById("popWord");
const popType = document.getElementById("popType");
const popSuggestions = document.getElementById("popSuggestions");
const closePopoverBtn = document.getElementById("closePopoverBtn");

const corpusSearch = document.getElementById("corpusSearch");
const corpusBody = document.getElementById("corpusBody");
const corpusStats = document.getElementById("corpusStats");

let currentErrors = [];
let checkTimer = null;

// For preventing symbols interpreted as executable codes
function escapeHtml(str) {
  return str
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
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

  const isNonWord = err.type === "non-word";
  popType.classList.toggle("tag-non-word", isNonWord);
  popType.classList.toggle("tag-real-word", !isNonWord);

  popSuggestions.innerHTML = "";

  if (!err.suggestions || !err.suggestions.length) {
    popSuggestions.innerHTML = `<span class="hint">No suggestion...</span>`;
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

  editor.value = updated;
  inlinePopover.classList.add("hidden");
  runSpellCheck();
}


function formatSuggestionWords(suggestions) {
  if (!Array.isArray(suggestions) || !suggestions.length) {
    return "[]";
  }
  const words = suggestions.map((sug) =>
    typeof sug === "string" ? sug : sug.word
  );
  return `[${words.map((w) => `'${escapeHtml(w)}'`).join(", ")}]`;
}

function updateStatus(errors, hasText) {
  if (!hasText) {
    statusText.textContent = "Loading...";
    return;
  }
  if (errors.length === 0) {
    statusText.textContent = "No errors!";
    return;
   } 
  const header =
      `Found ${errors.length} errors. `;

  const lines = errors.map((err) => {
    const typeLabel = err.type === "non-word" ? "non-word" : "real-word";
    const word = escapeHtml(err.word || "");
    const sugList = formatSuggestionWords(err.suggestions);
    
    return (
      `[${typeLabel}] '${word}'\n` +
      `    Suggestions: ${sugList}\n`
  );
  });

  statusText.innerHTML =
    `${escapeHtml(header)}<br><br>` +
    `<span class="status-summary-block">${lines.join("<br>")}</span>`;
}

async function runSpellCheck() {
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
  const res = await fetch(`/api/corpus?q=${q}`);
  if (!res.ok) return;

  const data = await res.json();
  corpusStats.textContent = `${data.filtered_count.toLocaleString()} / ${data.total_unique.toLocaleString()} unique words`;

  if (!data.words.length) {
    corpusBody.innerHTML = `<tr><td colspan="2" class="hint">No matching words.</td></tr>`;
    return;
  }

  const visible = [...data.words]
    .sort((a, b) => b.count - a.count)
    .slice(0, 300);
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

// Inline popover for error tokens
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
  clearTimeout(checkTimer);
  checkTimer = setTimeout(runSpellCheck, 250);
});

editor.addEventListener("scroll", syncScroll);

closePopoverBtn.addEventListener("click", () => {
  inlinePopover.classList.add("hidden");
});

corpusSearch.addEventListener("input", loadCorpus);

loadCorpus();