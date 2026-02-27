/**
 * Movie AI Chatbot - Frontend logic.
 * API base URL: relative to current host (same-origin when served by Flask).
 */
const API_BASE_URL = window.location.origin || "";

const chatContainer = document.getElementById("chat-container");
const chatInput = document.getElementById("chat-input");
const sendButton = document.getElementById("send-button");
const statusMessage = document.getElementById("status-message");
const errorMessage = document.getElementById("error-message");

let searchMode = "SEMANTIC_SEARCH";
let isTyping = false;

function formatTextForDisplay(text) {
  if (typeof marked === "undefined") return text.replace(/\n/g, "<br>");
  marked.setOptions({ breaks: true, gfm: true });
  return marked.parse(text);
}

function typeWriter(element, formattedHtml, delay = 5) {
  const tempDiv = document.createElement("div");
  tempDiv.innerHTML = formattedHtml;
  const pureText = tempDiv.textContent || tempDiv.innerText || "";

  let i = 0;
  element.innerHTML = "";
  const step = 3;

  function type() {
    if (i < pureText.length) {
      const chunk = pureText.substring(i, i + step);
      element.innerHTML += chunk;
      i += step;
      chatContainer.scrollTop = chatContainer.scrollHeight;

      let lastChild = element.querySelector(".typing-effect");
      if (!lastChild) {
        const cursor = document.createElement("span");
        cursor.className = "typing-effect";
        element.appendChild(cursor);
      } else {
        element.appendChild(lastChild);
      }
      setTimeout(type, delay);
    } else {
      element.innerHTML = formattedHtml;
      const cursor = element.querySelector(".typing-effect");
      if (cursor) cursor.remove();
      isTyping = false;
      chatContainer.scrollTop = chatContainer.scrollHeight;
    }
  }
  type();
}

function addMessage(text, isUser, toolUsed = null) {
  const msgDiv = document.createElement("div");
  msgDiv.className = `message text-gray-100 ${isUser ? "user-message" : "ai-message"}`;
  msgDiv.style.alignSelf = isUser ? "flex-end" : "flex-start";

  const formattedHtml = formatTextForDisplay(text);

  let toolInfo = "";
  if (!isUser && toolUsed && toolUsed !== "none") {
    const toolMap = {
      semantic: '<span style="color: var(--color-primary);">🔍 Semantic Search (Pinecone)</span>',
      tfidf: '<span style="color: var(--color-secondary);">⭐ Gợi ý Phim Tương tự (TF-IDF)</span>',
    };
    const toolName = toolMap[toolUsed] || "Đang sử dụng Tool";
    toolInfo = `<div class="mb-2 pb-2 border-b border-gray-700 text-xs font-semibold">${toolName}</div>`;
  }

  if (isUser) {
    msgDiv.innerHTML = formattedHtml;
    chatContainer.appendChild(msgDiv);
  } else {
    msgDiv.innerHTML = toolInfo;
    const contentDiv = document.createElement("div");
    msgDiv.appendChild(contentDiv);
    chatContainer.appendChild(msgDiv);
    isTyping = true;
    typeWriter(contentDiv, formattedHtml);
  }

  chatContainer.scrollTop = chatContainer.scrollHeight;
}

document.querySelectorAll(".mode-button").forEach((button) => {
  button.addEventListener("click", () => {
    const newMode = button.getAttribute("data-mode");
    searchMode = newMode;

    document.querySelectorAll(".mode-button").forEach((btn) => btn.classList.remove("active"));
    button.classList.add("active");

    const welcomeText =
      newMode === "SEMANTIC_SEARCH"
        ? "Bạn đang ở chế độ **Tìm kiếm Ngữ nghĩa**. Hãy nhập mô tả hoặc cốt truyện."
        : "Bạn đang ở chế độ **Gợi ý Phim Tương tự**. Hãy nhập tên phim gốc.";
    addMessage(welcomeText, false);
  });
});

function setStatus(isLoading, errorText = "") {
  sendButton.disabled = isLoading;
  sendButton.innerHTML = isLoading
    ? '<div class="w-6 h-6 border-4 border-t-4 border-t-white border-gray-400 rounded-full animate-spin"></div>'
    : '<svg class="w-6 h-6" fill="currentColor" viewBox="0 0 24 24"><path d="M2.01 21L23 12 2.01 3 2 10l15 2-15 2z"></path></svg>';

  statusMessage.classList.toggle("hidden", !isLoading);
  errorMessage.classList.add("hidden");
  if (errorText) {
    errorMessage.textContent = errorText;
    errorMessage.classList.remove("hidden");
  }
}

async function sendMessage() {
  if (isTyping) return;
  const query = chatInput.value.trim();
  if (!query) return;

  const finalQuery = `[MODE: ${searchMode}] ${query}`;

  addMessage(query, true);
  chatInput.value = "";
  setStatus(true);

  const url = `${API_BASE_URL}/chat`;

  try {
    const response = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ query: finalQuery }),
    });
    const data = await response.json();

    if (!response.ok) {
      throw new Error(data.response || data.error || `HTTP ${response.status}`);
    }

    addMessage(data.response, false, data.tool_used);
  } catch (error) {
    console.error("Chatbot Error:", error);
    const errorMsg = `Lỗi kết nối: ${error.message}`;
    addMessage(errorMsg, false);
    setStatus(false, errorMsg);
  } finally {
    setStatus(false);
  }
}
