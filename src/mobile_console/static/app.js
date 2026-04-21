const state = {
  sending: false,
  readTimer: null,
};

const statusBar = document.getElementById("statusBar");
const refreshBtn = document.getElementById("refreshBtn");
const composer = document.getElementById("composer");
const messageInput = document.getElementById("messageInput");
const sendBtn = document.getElementById("sendBtn");
const clearBtn = document.getElementById("clearBtn");
const clearBridgeBtn = document.getElementById("clearBridgeBtn");
const accessKeyInput = document.getElementById("accessKey");
const eventLog = document.getElementById("eventLog");
const replyText = document.getElementById("replyText");

accessKeyInput.value = window.localStorage.getItem("mobile_console_access_key") || "";

function setStatus(text, kind = "normal") {
  statusBar.textContent = text;
  statusBar.dataset.kind = kind;
}

function setSending(flag) {
  state.sending = flag;
  sendBtn.disabled = flag;
  refreshBtn.disabled = flag;
  clearBridgeBtn.disabled = flag;
  sendBtn.textContent = flag ? "发送中" : "发送";
}

function saveAccessKey() {
  window.localStorage.setItem("mobile_console_access_key", accessKeyInput.value.trim());
}

function nowText() {
  return new Date().toLocaleTimeString("zh-CN", {
    hour: "2-digit",
    minute: "2-digit",
    second: "2-digit",
  });
}

function addLog(text, kind = "info") {
  const item = document.createElement("div");
  item.className = `log-item ${kind}`;

  const time = document.createElement("span");
  time.className = "log-time";
  time.textContent = nowText();

  const body = document.createElement("span");
  body.className = "log-text";
  body.textContent = text;

  item.appendChild(time);
  item.appendChild(body);
  eventLog.prepend(item);
}

async function loadStatus() {
  const response = await fetch("/api/status", { cache: "no-store" });
  const data = await response.json();
  const bridge = data.bridge || {};
  const urls = Array.isArray(data.local_urls) ? data.local_urls : [];
  const urlText = urls.length ? ` 手机地址：${urls[0]}` : "";
  if (bridge.connected) {
    setStatus(`已连到当前 Codex。你发的话会直接送进去。${urlText}`, "ok");
  } else {
    const reason = bridge.error ? ` 原因：${bridge.error}` : "";
    setStatus(`还没连上当前 Codex。${reason}${urlText}`, "error");
  }
}

async function readReply(silent = false) {
  try {
    const response = await fetch("/api/bridge/read", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
      },
      body: JSON.stringify({
        message: "read",
        access_key: accessKeyInput.value.trim() || null,
      }),
    });
    const data = await response.json().catch(() => ({}));
    if (!response.ok) {
      throw new Error(data.detail || "读取失败");
    }
    replyText.textContent = data.text || "当前没有读到可见文字。";
    if (!silent) {
      addLog("系统：当前回复已刷新", "ok");
    }
  } catch (error) {
    setStatus(`读取失败：${error.message}`, "error");
    if (!silent) {
      addLog(`系统：读取失败：${error.message}`, "error");
    }
  }
}

async function sendBridgeMessage(rawText) {
  const text = String(rawText || "").trim();
  if (!text || state.sending) {
    return;
  }

  saveAccessKey();
  setSending(true);
  addLog(`你：${text}`, "send");

  try {
    const response = await fetch("/api/bridge/send", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
      },
      body: JSON.stringify({
        message: text,
        access_key: accessKeyInput.value.trim() || null,
      }),
    });
    const data = await response.json().catch(() => ({}));
    if (!response.ok) {
      throw new Error(data.detail || "发送失败");
    }
    messageInput.value = "";
    setStatus("已送进当前 Codex。下面会自动刷新成文字回复。", "ok");
    addLog("系统：消息已送进当前 Codex", "ok");
    window.setTimeout(() => readReply(true), 1000);
    window.setTimeout(() => readReply(true), 2800);
  } catch (error) {
    setStatus(`发送失败：${error.message}`, "error");
    addLog(`系统：发送失败：${error.message}`, "error");
  } finally {
    setSending(false);
  }
}

async function clearBridgeInput() {
  if (state.sending) {
    return;
  }

  saveAccessKey();
  setSending(true);
  try {
    const response = await fetch("/api/bridge/clear", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
      },
      body: JSON.stringify({
        message: "clear",
        access_key: accessKeyInput.value.trim() || null,
      }),
    });
    const data = await response.json().catch(() => ({}));
    if (!response.ok) {
      throw new Error(data.detail || "清空失败");
    }
    setStatus("当前 Codex 输入框已清空。", "ok");
    addLog("系统：当前 Codex 输入框已清空", "ok");
    window.setTimeout(() => readReply(true), 500);
  } catch (error) {
    setStatus(`清空失败：${error.message}`, "error");
    addLog(`系统：清空失败：${error.message}`, "error");
  } finally {
    setSending(false);
  }
}

function startReadLoop() {
  if (state.readTimer) {
    window.clearInterval(state.readTimer);
  }
  state.readTimer = window.setInterval(() => {
    readReply(true);
  }, 4000);
}

composer.addEventListener("submit", (event) => {
  event.preventDefault();
  sendBridgeMessage(messageInput.value);
});

messageInput.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey) {
    event.preventDefault();
    sendBridgeMessage(messageInput.value);
  }
});

refreshBtn.addEventListener("click", () => {
  readReply();
});

clearBtn.addEventListener("click", () => {
  messageInput.value = "";
  eventLog.innerHTML = "";
  addLog("系统：本页记录已清空", "info");
});

clearBridgeBtn.addEventListener("click", () => {
  clearBridgeInput();
});

accessKeyInput.addEventListener("change", () => {
  saveAccessKey();
  readReply(true);
});

window.addEventListener("beforeunload", () => {
  if (state.readTimer) {
    window.clearInterval(state.readTimer);
  }
});

async function boot() {
  addLog("系统：手机聊天桥已启动", "info");
  await loadStatus();
  await readReply(true);
  startReadLoop();
}

boot().catch((error) => {
  setStatus(`启动失败：${error.message}`, "error");
  addLog(`系统：启动失败：${error.message}`, "error");
});
