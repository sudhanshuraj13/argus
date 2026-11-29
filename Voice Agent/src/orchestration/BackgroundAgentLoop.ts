/**
 * BackgroundAgentLoop.ts
 *
 * Multi-step Chrome MV3 agent loop surviving page navigations & reloads,
 * pairing SitePlaybooks + IndexedDomAgent + RiskClassifier + voice confirmation.
 */

import { HttpAIProvider } from "~/ai/providers/HttpAIProvider"
import {
  captureIndexedDomInPage,
  executeIndexedActionInPage,
  type PageActionCommand,
  type PageSnapshot
} from "~/automation/browser/IndexedDomAgent"
import { matchSitePlaybook, type ParsedPlaybook } from "~/orchestration/SitePlaybooks"
import { RiskClassifier } from "~/safety/RiskClassifier"
import type { BackendBridge, PendingTask } from "~/services/BackendBridge"
import type { ArgusProviderSettings } from "~/settings/ProviderSettings"

async function waitForTabReady(tabId: number, timeoutMs = 12000): Promise<void> {
  try {
    const current = await chrome.tabs.get(tabId)
    if (current.status === "complete") return
  } catch {
    return
  }

  await new Promise<void>((resolve) => {
    const timer = setTimeout(() => {
      chrome.tabs.onUpdated.removeListener(listener)
      resolve()
    }, timeoutMs)

    const listener = (updatedId: number, info: chrome.tabs.TabChangeInfo) => {
      if (updatedId === tabId && info.status === "complete") {
        clearTimeout(timer)
        chrome.tabs.onUpdated.removeListener(listener)
        resolve()
      }
    }
    chrome.tabs.onUpdated.addListener(listener)
  })
}

async function getOrCreateActiveTab(): Promise<chrome.tabs.Tab> {
  const [active] = await chrome.tabs.query({ active: true, currentWindow: true })
  if (active?.id) return active
  return chrome.tabs.create({ url: "https://www.google.com", active: true })
}

async function runInPage<TArgs extends unknown[], TResult>(
  tabId: number,
  func: (...args: TArgs) => TResult,
  args: TArgs
): Promise<TResult> {
  const results = await chrome.scripting.executeScript({
    target: { tabId },
    func,
    args
  })
  return results[0]?.result as TResult
}

async function sleep(ms: number): Promise<void> {
  await new Promise((r) => setTimeout(r, ms))
}

export class BackgroundAgentLoop {
  private readonly riskClassifier = new RiskClassifier()

  constructor(private readonly bridge: BackendBridge) {}

  async executeTask(task: PendingTask, settings: ArgusProviderSettings): Promise<string> {
    const playbook = matchSitePlaybook(task.command)
    if (playbook) {
      return this.executePlaybook(task.task_id, playbook)
    }
    return this.executeGeneralLoop(task.task_id, task.command, settings)
  }

  private async executePlaybook(taskId: string, playbook: ParsedPlaybook): Promise<string> {
    if (playbook.kind === "read_page") {
      const tab = await getOrCreateActiveTab()
      if (!tab.id) throw new Error("No active browser tab found.")
      const snap = await runInPage(tab.id, captureIndexedDomInPage, [30])
      return `You are on ${snap.title || snap.url}. ${snap.summary.slice(0, 350)}`
    }

    if (playbook.kind === "youtube_play") {
      await this.bridge.reportProgress(taskId, `Searching YouTube for ${playbook.query}.`, true)
      const searchUrl = `https://www.youtube.com/results?search_query=${encodeURIComponent(playbook.query)}`
      const tab = await chrome.tabs.create({ url: searchUrl, active: true })
      if (!tab.id) throw new Error("Could not open YouTube tab.")
      await waitForTabReady(tab.id)
      await sleep(1200)

      const snap = await runInPage(tab.id, captureIndexedDomInPage, [50])
      const videoLink = snap.elements.find(
        (el) => el.href && el.href.includes("/watch?v=") && el.label.length > 2
      )
      if (!videoLink) {
        return `I opened YouTube search results for ${playbook.query}, but could not auto-select a video.`
      }
      await runInPage(tab.id, executeIndexedActionInPage, [{ kind: "click", elementId: videoLink.id }])
      return `Playing ${videoLink.label} on YouTube.`
    }

    if (playbook.kind === "amazon_shop" || playbook.kind === "flipkart_shop") {
      const isAmazon = playbook.kind === "amazon_shop"
      const siteName = isAmazon ? "Amazon" : "Flipkart"
      await this.bridge.reportProgress(taskId, `Searching ${siteName} for ${playbook.query}.`, true)

      const url = isAmazon
        ? `https://www.amazon.in/s?k=${encodeURIComponent(playbook.query)}`
        : `https://www.flipkart.com/search?q=${encodeURIComponent(playbook.query)}`
      const tab = await chrome.tabs.create({ url, active: true })
      if (!tab.id) throw new Error(`Could not open ${siteName} tab.`)
      await waitForTabReady(tab.id)
      await sleep(1200)

      const snap = await runInPage(tab.id, captureIndexedDomInPage, [60])
      const productLinks = snap.elements.filter((el) => {
        if (el.tag !== "a" || !el.href || el.label.length < 12) return false
        return isAmazon ? el.href.includes("/dp/") : el.href.includes("/p/")
      })

      if (productLinks.length === 0) {
        return `I opened ${siteName} results for ${playbook.query}. ${snap.summary.slice(0, 220)}`
      }

      const top = productLinks[0]!
      if (!playbook.autoBuyIntent) {
        const preview = productLinks.slice(0, 3).map((p, idx) => `${idx + 1}. ${p.label.slice(0, 70)}`).join(". ")
        return `On ${siteName}, top results for ${playbook.query} are: ${preview}`
      }

      const approved = await this.bridge.requestConfirmation(
        taskId,
        `I found ${top.label.slice(0, 80)} on ${siteName}. Say yes to open it and add it to your cart, or say cancel.`
      )
      if (!approved) {
        return `Okay, cancelled ordering ${playbook.query} on ${siteName}.`
      }

      await runInPage(tab.id, executeIndexedActionInPage, [{ kind: "click", elementId: top.id }])
      await waitForTabReady(tab.id)
      await sleep(1200)

      const productSnap = await runInPage(tab.id, captureIndexedDomInPage, [60])
      const addToCartBtn = productSnap.elements.find((el) =>
        /add to cart/i.test(el.label)
      )
      if (!addToCartBtn) {
        return `Opened ${top.label.slice(0, 60)} on ${siteName}, please check the page to finish adding to cart.`
      }
      await runInPage(tab.id, executeIndexedActionInPage, [{ kind: "click", elementId: addToCartBtn.id }])
      return `Added ${top.label.slice(0, 60)} to your ${siteName} cart. Review checkout whenever you are ready.`
    }

    if (playbook.kind === "gmail_compose") {
      await this.bridge.reportProgress(taskId, `Opening Gmail to compose an email to ${playbook.recipient}.`, true)
      const composeUrl = `https://mail.google.com/mail/u/0/?view=cm&fs=1&to=${encodeURIComponent(playbook.recipient || "")}&su=${encodeURIComponent(playbook.subject || "")}&body=${encodeURIComponent(playbook.body || "")}`
      const tab = await chrome.tabs.create({ url: composeUrl, active: true })
      if (!tab.id) throw new Error("Could not open Gmail tab.")
      await waitForTabReady(tab.id)
      await sleep(1800)

      const approved = await this.bridge.requestConfirmation(
        taskId,
        `Email ready for ${playbook.recipient}: ${playbook.body || playbook.subject}. Say yes to send it, or cancel.`
      )
      if (!approved) {
        return "Okay, I left the email as a draft and did not send it."
      }

      const snap = await runInPage(tab.id, captureIndexedDomInPage, [50])
      const sendBtn = snap.elements.find((el) => /^send$/i.test(el.label) || /\bsend\b/i.test(el.label))
      if (!sendBtn) {
        return "Your email draft is open in Gmail, please click Send manually."
      }
      await runInPage(tab.id, executeIndexedActionInPage, [{ kind: "click", elementId: sendBtn.id }])
      return `Sent your email to ${playbook.recipient}.`
    }

    return "Browser playbook finished."
  }

  private async executeGeneralLoop(
    taskId: string,
    goal: string,
    settings: ArgusProviderSettings
  ): Promise<string> {
    const tab = await getOrCreateActiveTab()
    if (!tab.id) throw new Error("No active tab available.")

    if (settings.primaryProvider === "mock") {
      const snap = await runInPage(tab.id, captureIndexedDomInPage, [30])
      return `You are on ${snap.title || snap.url}. ${snap.summary.slice(0, 260)}`
    }

    const ai = new HttpAIProvider(settings)
    const history: string[] = []
    const maxSteps = 8

    for (let step = 1; step <= maxSteps; step++) {
      await waitForTabReady(tab.id)
      const snap: PageSnapshot = await runInPage(tab.id, captureIndexedDomInPage, [50])
      const elementsList = snap.elements
        .slice(0, 40)
        .map((e) => `[${e.id}] ${e.role}: ${e.label}`)
        .join("\n")

      const prompt = [
        `User Goal: ${goal}`,
        `Current URL: ${snap.url}`,
        `Page Title: ${snap.title}`,
        `Previous Steps: ${history.join(" | ") || "none"}`,
        `Interactive Elements:\n${elementsList}`,
        `Reply ONLY with JSON: {"action":"click|type|scroll|navigate|done","elementId":number,"text":string,"submit":boolean,"url":string,"summary":string,"requiresConfirmation":boolean,"confirmPrompt":string}`
      ].join("\n\n")

      const raw = await ai.complete([
        { role: "system", content: "You are a precise browser automation planner. Output valid JSON only." },
        { role: "user", content: prompt }
      ])
      let parsed: Record<string, any>
      try {
        const jsonMatch = raw.match(/\{[\s\S]*\}/)
        parsed = JSON.parse(jsonMatch ? jsonMatch[0] : raw)
      } catch {
        return `Finished browsing ${snap.title || snap.url}.`
      }

      if (parsed.action === "done") {
        return String(parsed.summary || `Completed "${goal}" on ${snap.title || snap.url}.`)
      }

      const risk = this.riskClassifier.classify({
        id: `step-${step}`,
        kind: parsed.action === "type" ? "type" : "click",
        description: String(parsed.confirmPrompt || parsed.summary || goal),
        value: parsed.text
      })

      if (risk === "blocked") {
        return "Stopped for your safety: ARGUS does not enter OTPs, passwords, or bank transfers."
      }

      if (risk === "confirmation_required" || parsed.requiresConfirmation) {
        const approved = await this.bridge.requestConfirmation(
          taskId,
          String(parsed.confirmPrompt || `Say yes to proceed with ${goal}, or say cancel.`)
        )
        if (!approved) {
          return `Cancelled ${goal} before the sensitive step.`
        }
      }

      if (parsed.action === "navigate" && parsed.url) {
        await chrome.tabs.update(tab.id, { url: String(parsed.url) })
        history.push(`navigated to ${parsed.url}`)
        await sleep(1000)
        continue
      }

      const cmd: PageActionCommand = {
        kind: parsed.action === "type" ? "type" : parsed.action === "scroll" ? "scroll" : "click",
        elementId: typeof parsed.elementId === "number" ? parsed.elementId : undefined,
        text: typeof parsed.text === "string" ? parsed.text : undefined,
        submit: Boolean(parsed.submit)
      }
      const res = await runInPage(tab.id, executeIndexedActionInPage, [cmd])
      history.push(res.message)
      await sleep(900)
    }

    return `Completed steps for "${goal}".`
  }
}
