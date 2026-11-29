/**
 * ARGUS background service worker.
 *
 * Handles privileged Chrome API calls (e.g. tab creation) that cannot run
 * inside content scripts or the side-panel context.
 * Also opens the ARGUS side panel on extension icon click so that
 * ARGUS is accessible on every tab — including chrome://newtab.
 */

export interface ArgusBackgroundMessage {
  type: "ARGUS_NEW_TAB" | "ARGUS_EXECUTE_ON_TAB"
  url?: string | undefined
  command?: string | undefined
}

export interface ArgusBackgroundResponse {
  ok: boolean
  tabId?: number | undefined
  error?: string | undefined
}

// ─── Open side panel when the toolbar icon is clicked ────────────────────────
chrome.sidePanel.setPanelBehavior({ openPanelOnActionClick: true }).catch(() => {
  // Fallback: if setPanelBehavior is not supported, use action click listener
})

// ─── Message router ─────────────────────────────────────────────────────────
chrome.runtime.onMessage.addListener(
  (
    message: ArgusBackgroundMessage,
    _sender: chrome.runtime.MessageSender,
    sendResponse: (response: ArgusBackgroundResponse) => void
  ) => {
    if (message.type === "ARGUS_NEW_TAB") {
      chrome.tabs
        .create({ url: message.url ?? "chrome://newtab", active: true })
        .then((tab) => sendResponse({ ok: true, tabId: tab.id }))
        .catch((error) =>
          sendResponse({ ok: false, error: error instanceof Error ? error.message : String(error) })
        )
      return true
    }

    if (message.type === "ARGUS_EXECUTE_ON_TAB") {
      // Forward the command to the content script in the active tab
      chrome.tabs.query({ active: true, currentWindow: true }).then(([tab]) => {
        if (!tab?.id) {
          sendResponse({ ok: false, error: "No active tab found." })
          return
        }
        chrome.tabs
          .sendMessage(tab.id, { type: "ARGUS_RUN_COMMAND", command: message.command })
          .then(() => sendResponse({ ok: true, tabId: tab.id }))
          .catch((error) =>
            sendResponse({ ok: false, error: error instanceof Error ? error.message : String(error) })
          )
      })
      return true
    }
  }
)

// ─── Hardware / RaspberryPiBackend Polling Bridge ────────────────────────────
import { BackendBridge } from "~/services/BackendBridge"
import { BackgroundAgentLoop } from "~/orchestration/BackgroundAgentLoop"
import { ProviderSettingsStore } from "~/settings/ProviderSettings"

const settingsStore = new ProviderSettingsStore()
const bridge = new BackendBridge("http://127.0.0.1:8000", 1000)
const agentLoop = new BackgroundAgentLoop(bridge)

void settingsStore.load().then((loaded) => {
  if (loaded.backendUrl) {
    bridge.setBackendUrl(loaded.backendUrl)
  }
})

if (chrome.storage?.onChanged) {
  chrome.storage.onChanged.addListener((changes, areaName) => {
    if (areaName !== "local") return
    const updated = changes["argus.providerSettings"]?.newValue as { backendUrl?: string } | undefined
    if (updated?.backendUrl) {
      bridge.setBackendUrl(updated.backendUrl)
    }
  })
}

bridge.startPolling(async (task) => {
  console.log(`[ARGUS Background] Received command from voice bridge: "${task.command}"`)

  const rawCmd = (task.command || "").toLowerCase().trim().replace(/[.,!?;:]+$/, "")

  // Fast direct navigation dictionary
  const directUrls: Record<string, string> = {
    "open youtube": "https://www.youtube.com",
    "go to youtube": "https://www.youtube.com",
    "open google": "https://www.google.com",
    "go to google": "https://www.google.com",
    "open amazon": "https://www.amazon.in",
    "go to amazon": "https://www.amazon.in",
    "open flipkart": "https://www.flipkart.com",
    "go to flipkart": "https://www.flipkart.com",
    "open gmail": "https://mail.google.com",
    "go to gmail": "https://mail.google.com",
    "open wikipedia": "https://www.wikipedia.org",
    "go to wikipedia": "https://www.wikipedia.org",
    "open reddit": "https://www.reddit.com",
    "go to reddit": "https://www.reddit.com",
    "open github": "https://www.github.com",
    "go to github": "https://www.github.com",
  }

  // 1. Direct website navigation
  if (directUrls[rawCmd]) {
    await chrome.tabs.create({ url: directUrls[rawCmd], active: true })
    console.log(`[ARGUS Background] Opened ${directUrls[rawCmd]}`)
    return `Opened ${directUrls[rawCmd]} in a new tab.`
  }

  // 2. Direct URL commands (e.g. "open https://...")
  if (rawCmd.startsWith("open http") || rawCmd.startsWith("go to http")) {
    const url = rawCmd.replace(/^(open|go to)\s+/, "")
    await chrome.tabs.create({ url, active: true })
    return `Opened ${url} in a new tab.`
  }

  // 3. Multi-step Playbook + Indexed DOM Background Agent Loop (YouTube, Amazon, Flipkart, Gmail, general)
  try {
    const currentSettings = await settingsStore.load()
    return await agentLoop.executeTask(task, currentSettings)
  } catch (agentErr: any) {
    // 4. Fallback to Google Search or active content script if needed
    if (rawCmd.startsWith("search ") || rawCmd.startsWith("search for ")) {
      const query = rawCmd.replace(/^search\s+(for\s+)?/, "")
      await chrome.tabs.create({ url: `https://www.google.com/search?q=${encodeURIComponent(query)}`, active: true })
      return `Searched Google for "${query}".`
    }

    const [tab] = await chrome.tabs.query({ active: true, currentWindow: true })
    if (tab?.id) {
      const response = await chrome.tabs.sendMessage(tab.id, {
        type: "ARGUS_RUN_COMMAND",
        command: task.command,
      })
      if (response?.ok) {
        return response.result || `Command "${task.command}" executed.`
      }
    }
    throw agentErr
  }
})

