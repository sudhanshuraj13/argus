/**
 * BackgroundAgentLoop.ts
 *
 * Multi-step Chrome MV3 agent loop surviving page navigations & reloads,
 * pairing SitePlaybooks + CdpBrowserDriver (chrome.debugger) +
 * IndexedDomAgent fallback + RiskClassifier + voice confirmation.
 */

import { HttpAIProvider } from "~/ai/providers/HttpAIProvider"
import { CdpBrowserDriver } from "~/automation/browser/CdpBrowserDriver"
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
    const cdp = new CdpBrowserDriver()

    try {
      if (playbook.kind === "read_page") {
        const tab = await getOrCreateActiveTab()
        if (!tab.id) throw new Error("No active browser tab found.")
        try {
          await cdp.attach(tab.id)
          const readable = await cdp.extractReadableText(1200)
          const headingText = readable.headings.length
            ? ` Main headings: ${readable.headings.slice(0, 3).join(", ")}.`
            : ""
          return `You are on ${readable.title || readable.url}.${headingText} ${readable.summaryText.slice(0, 420)}`
        } catch {
          const snap = await runInPage(tab.id, captureIndexedDomInPage, [30])
          return `You are on ${snap.title || snap.url}. ${snap.summary.slice(0, 350)}`
        }
      }

      if (playbook.kind === "youtube_play") {
        await this.bridge.reportProgress(taskId, `Searching YouTube for ${playbook.query}.`, true)
        const searchUrl = `https://www.youtube.com/results?search_query=${encodeURIComponent(playbook.query)}`
        const tab = await chrome.tabs.create({ url: searchUrl, active: true })
        if (!tab.id) throw new Error("Could not open YouTube tab.")
        await waitForTabReady(tab.id)

        await cdp.attach(tab.id)
        const selector = "ytd-video-renderer a#video-title[href*='/watch?v='], a#video-title[href*='/watch?v=']"
        const ready = await cdp.waitForSelector(selector, 6500)
        if (!ready) {
          return `I opened YouTube search results for ${playbook.query}, but no video results loaded in time.`
        }

        const videoInfo = await cdp.evaluate<{ title: string; href: string } | null>(
          `(() => {
            const el = document.querySelector(${JSON.stringify(selector)});
            if (!el) return null;
            return {
              title: (el.getAttribute("title") || el.textContent || "").trim(),
              href: el.href || ""
            };
          })()`
        )

        const clicked = await cdp.clickSelector(selector)
        await sleep(1000)

        const currentTab = await chrome.tabs.get(tab.id)
        if ((!clicked || !currentTab.url?.includes("/watch?v=")) && videoInfo?.href) {
          await chrome.tabs.update(tab.id, { url: videoInfo.href })
          await waitForTabReady(tab.id)
        }

        const label = videoInfo?.title || playbook.query
        return `Playing ${label} on YouTube.`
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

        await cdp.attach(tab.id)
        const itemSelector = isAmazon
          ? "div[data-component-type='s-search-result'] h2 a[href*='/dp/'], a[href*='/dp/']"
          : "a[href*='/p/']"
        await cdp.waitForSelector(itemSelector, 6000)

        const items = await cdp.evaluate<Array<{ title: string; href: string; price: string }>>(
          isAmazon
            ? `(() => {
                const cards = Array.from(document.querySelectorAll("div[data-component-type='s-search-result']"));
                const out = [];
                for (const card of cards) {
                  const link = card.querySelector("h2 a[href*='/dp/'], a[href*='/dp/']");
                  if (!link) continue;
                  const title = (link.textContent || "").trim();
                  const priceEl = card.querySelector(".a-price .a-offscreen");
                  const price = priceEl ? (priceEl.textContent || "").trim() : "";
                  if (title.length > 6) out.push({ title: title.slice(0, 75), href: link.href, price });
                  if (out.length >= 3) break;
                }
                return out;
              })()`
            : `(() => {
                const links = Array.from(document.querySelectorAll("a[href*='/p/']"));
                const out = [];
                const seen = new Set();
                for (const link of links) {
                  const href = link.href || "";
                  if (!href || seen.has(href)) continue;
                  const title = (link.textContent || "").replace(/\\s+/g, " ").trim();
                  if (title.length < 10) continue;
                  seen.add(href);
                  out.push({ title: title.slice(0, 75), href, price: "" });
                  if (out.length >= 3) break;
                }
                return out;
              })()`
        )

        if (!items.length) {
          const readable = await cdp.extractReadableText(260)
          return `I opened ${siteName} results for ${playbook.query}. ${readable.summaryText}`
        }

        const top = items[0]!
        if (!playbook.autoBuyIntent) {
          const preview = items
            .map((p, idx) => `${idx + 1}. ${p.title}${p.price ? ` for ${p.price}` : ""}`)
            .join(". ")
          return `On ${siteName}, top results for ${playbook.query} are: ${preview}`
        }

        const approved = await this.bridge.requestConfirmation(
          taskId,
          `I found ${top.title}${top.price ? ` for ${top.price}` : ""} on ${siteName}. Say yes to open it and add it to your cart, or say cancel.`
        )
        if (!approved) {
          return `Okay, cancelled ordering ${playbook.query} on ${siteName}.`
        }

        await chrome.tabs.update(tab.id, { url: top.href })
        await waitForTabReady(tab.id)

        const cartSelector = isAmazon ? "#add-to-cart-button, input[name='submit.add-to-cart']" : "button"
        await cdp.waitForSelector(cartSelector, 5500)

        let added = false
        if (isAmazon) {
          added = await cdp.clickSelector("#add-to-cart-button, input[name='submit.add-to-cart']")
        } else {
          const fkCartX = await cdp.evaluate<{ x: number; y: number } | null>(
            `(() => {
              const btn = Array.from(document.querySelectorAll("button")).find((b) => /add to cart/i.test(b.textContent || ""));
              if (!btn) return null;
              btn.scrollIntoView({ behavior: "instant", block: "center" });
              const r = btn.getBoundingClientRect();
              return r.width > 0 ? { x: r.left + r.width / 2, y: r.top + r.height / 2 } : null;
            })()`
          )
          if (fkCartX) {
            await cdp.clickPoint(fkCartX.x, fkCartX.y)
            added = true
          }
        }

        if (!added) {
          return `Opened ${top.title} on ${siteName}, please check the page to finish adding to cart.`
        }
        return `Added ${top.title} to your ${siteName} cart. Review checkout whenever you are ready.`
      }

      if (playbook.kind === "gmail_compose") {
        await this.bridge.reportProgress(taskId, `Opening Gmail to compose an email to ${playbook.recipient}.`, true)
        const composeUrl = `https://mail.google.com/mail/u/0/?view=cm&fs=1&to=${encodeURIComponent(playbook.recipient || "")}&su=${encodeURIComponent(playbook.subject || "")}&body=${encodeURIComponent(playbook.body || "")}`
        const tab = await chrome.tabs.create({ url: composeUrl, active: true })
        if (!tab.id) throw new Error("Could not open Gmail tab.")
        await waitForTabReady(tab.id)

        await cdp.attach(tab.id)
        const bodySelector = "div[aria-label='Message Body'], div[role='textbox'][g_editable='true']"
        await cdp.waitForSelector(bodySelector, 7000)

        if (playbook.body) {
          const currentBody = await cdp.evaluate<string>(
            `(() => {
              const el = document.querySelector(${JSON.stringify(bodySelector)});
              return el ? (el.textContent || "").trim() : "";
            })()`
          )
          if (!currentBody) {
            await cdp.clickSelector(bodySelector)
            await sleep(100)
            await cdp.typeText(playbook.body, false)
          }
        }

        const approved = await this.bridge.requestConfirmation(
          taskId,
          `Email draft ready for ${playbook.recipient} with subject ${playbook.subject || "no subject"}: ${playbook.body || "empty message"}. Say yes to send it, or cancel.`
        )
        if (!approved) {
          return "Okay, I left the email as a draft and did not send it."
        }

        const sent = await cdp.clickSelector(
          "div[role='button'][data-tooltip*='Send'], div[role='button'][aria-label*='Send']"
        )
        if (!sent) {
          return "Your email draft is open in Gmail, please click Send manually."
        }
        return `Sent your email to ${playbook.recipient}.`
      }

      return "Browser playbook finished."
    } finally {
      await cdp.detach()
    }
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
    const cdp = new CdpBrowserDriver()
    let useCdp = false
    try {
      await cdp.attach(tab.id)
      useCdp = true
    } catch {
      useCdp = false
    }

    const history: string[] = []
    const maxSteps = 8

    try {
      for (let step = 1; step <= maxSteps; step++) {
        await waitForTabReady(tab.id)

        let currentUrl = tab.url || ""
        let pageTitle = tab.title || ""
        let elementsList = ""
        let axElements: Awaited<ReturnType<CdpBrowserDriver["captureAxTreeSnapshot"]>> = []
        let domSnap: PageSnapshot | null = null

        if (useCdp) {
          try {
            const readable = await cdp.extractReadableText(700)
            currentUrl = readable.url
            pageTitle = readable.title
            axElements = await cdp.captureAxTreeSnapshot(50)
            elementsList = axElements
              .slice(0, 40)
              .map((e) => `[${e.index}] ${e.role}: ${e.name}${e.value ? ` (value="${e.value}")` : ""}`)
              .join("\n")
          } catch {
            useCdp = false
          }
        }

        if (!useCdp) {
          domSnap = await runInPage(tab.id, captureIndexedDomInPage, [50])
          currentUrl = domSnap.url
          pageTitle = domSnap.title
          elementsList = domSnap.elements
            .slice(0, 40)
            .map((e) => `[${e.id}] ${e.role}: ${e.label}`)
            .join("\n")
        }

        const prompt = [
          `User Goal: ${goal}`,
          `Current URL: ${currentUrl}`,
          `Page Title: ${pageTitle}`,
          `Previous Steps: ${history.join(" | ") || "none"}`,
          `Interactive Elements:\n${elementsList}`,
          `Reply ONLY with JSON: {"action":"click|type|scroll|navigate|done","elementId":number,"text":string,"submit":boolean,"url":string,"summary":string,"requiresConfirmation":boolean,"confirmPrompt":string}`
        ].join("\n\n")

        const raw = await ai.complete([
          { role: "system", content: "You are a precise browser automation planner. Output valid JSON only, with no thinking tags or markdown." },
          { role: "user", content: prompt }
        ])

        let parsed: Record<string, any>
        try {
          const jsonMatch = raw.match(/\{[\s\S]*\}/)
          parsed = JSON.parse(jsonMatch ? jsonMatch[0] : raw)
        } catch {
          return `Finished browsing ${pageTitle || currentUrl}.`
        }

        if (parsed.action === "done") {
          return String(parsed.summary || `Completed "${goal}" on ${pageTitle || currentUrl}.`)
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

        if (useCdp) {
          if (parsed.action === "scroll") {
            await cdp.scrollBy(500)
            history.push("scrolled down")
          } else {
            const target = axElements.find((e) => e.index === Number(parsed.elementId))
            if (!target) {
              history.push(`element ${parsed.elementId} not found`)
            } else if (parsed.action === "type" && typeof parsed.text === "string") {
              await cdp.clickIndexedElement(target)
              await sleep(80)
              await cdp.typeText(parsed.text, Boolean(parsed.submit))
              history.push(`typed into [${target.index}] ${target.name}`)
            } else {
              await cdp.clickIndexedElement(target)
              history.push(`clicked [${target.index}] ${target.name}`)
            }
          }
        } else {
          const cmd: PageActionCommand = {
            kind: parsed.action === "type" ? "type" : parsed.action === "scroll" ? "scroll" : "click",
            elementId: typeof parsed.elementId === "number" ? parsed.elementId : undefined,
            text: typeof parsed.text === "string" ? parsed.text : undefined,
            submit: Boolean(parsed.submit)
          }
          const res = await runInPage(tab.id, executeIndexedActionInPage, [cmd])
          history.push(res.message)
        }

        await sleep(900)
      }

      return `Completed steps for "${goal}".`
    } finally {
      await cdp.detach()
    }
  }
}
