/**
 * CdpBrowserDriver.ts
 *
 * Nanobrowser-style Chrome DevTools Protocol (chrome.debugger) driver.
 * Provides real trusted mouse/keyboard input (Input.dispatchMouseEvent /
 * Input.insertText), Accessibility.getFullAXTree snapshots, and async
 * element-ready waiters that bypass page CSP and React/Polymer event traps.
 */

export interface CdpIndexedElement {
  index: number
  role: string
  name: string
  value?: string | undefined
  backendDOMNodeId?: number | undefined
  x: number
  y: number
  width: number
  height: number
}

export interface ReadablePageContent {
  title: string
  url: string
  headings: string[]
  summaryText: string
}

const INTERACTIVE_ROLES = new Set([
  "button",
  "link",
  "textbox",
  "searchbox",
  "combobox",
  "menuitem",
  "tab",
  "checkbox",
  "radio",
  "switch",
  "option"
])

export class CdpBrowserDriver {
  private attachedTabId: number | null = null
  private detachListener: ((source: chrome.debugger.Debuggee, reason: string) => void) | null = null

  async attach(tabId: number): Promise<void> {
    if (this.attachedTabId === tabId) return
    if (this.attachedTabId !== null) {
      await this.detach()
    }

    await new Promise<void>((resolve, reject) => {
      chrome.debugger.attach({ tabId }, "1.3", () => {
        const err = chrome.runtime.lastError
        if (err) {
          reject(new Error(err.message || "Failed to attach chrome.debugger"))
          return
        }
        resolve()
      })
    })

    this.attachedTabId = tabId
    this.detachListener = (source) => {
      if (source.tabId === tabId) {
        this.attachedTabId = null
      }
    }
    chrome.debugger.onDetach.addListener(this.detachListener)

    await Promise.allSettled([
      this.send("DOM.enable"),
      this.send("Accessibility.enable"),
      this.send("Runtime.enable")
    ])
  }

  async detach(): Promise<void> {
    const tabId = this.attachedTabId
    this.attachedTabId = null
    if (this.detachListener) {
      chrome.debugger.onDetach.removeListener(this.detachListener)
      this.detachListener = null
    }
    if (tabId === null) return

    await new Promise<void>((resolve) => {
      chrome.debugger.detach({ tabId }, () => {
        // Ignore errors if tab was already closed or detached
        void chrome.runtime.lastError
        resolve()
      })
    })
  }

  isAttached(): boolean {
    return this.attachedTabId !== null
  }

  private async send<T = any>(method: string, params?: Record<string, unknown>): Promise<T> {
    if (this.attachedTabId === null) {
      throw new Error("CdpBrowserDriver is not attached to any tab")
    }
    const tabId = this.attachedTabId
    return new Promise<T>((resolve, reject) => {
      chrome.debugger.sendCommand({ tabId }, method, params, (result) => {
        const err = chrome.runtime.lastError
        if (err) {
          reject(new Error(`${method} failed: ${err.message}`))
          return
        }
        resolve(result as T)
      })
    })
  }

  async evaluate<T = unknown>(expression: string): Promise<T> {
    const res = await this.send<{ result?: { value?: T }; exceptionDetails?: { text?: string } }>(
      "Runtime.evaluate",
      {
        expression,
        returnByValue: true,
        awaitPromise: true
      }
    )
    if (res.exceptionDetails) {
      throw new Error(res.exceptionDetails.text || "Runtime.evaluate exception")
    }
    return res.result?.value as T
  }

  async waitForSelector(selector: string, timeoutMs = 6000, pollMs = 200): Promise<boolean> {
    const deadline = Date.now() + timeoutMs
    const escaped = JSON.stringify(selector)
    while (Date.now() < deadline) {
      try {
        const found = await this.evaluate<boolean>(
          `(() => {
            const el = document.querySelector(${escaped});
            if (!el) return false;
            const r = el.getBoundingClientRect();
            return r.width > 0 && r.height > 0;
          })()`
        )
        if (found) return true
      } catch {
        // Page might be mid-navigation
      }
      await new Promise((r) => setTimeout(r, pollMs))
    }
    return false
  }

  async clickPoint(x: number, y: number): Promise<void> {
    await this.send("Input.dispatchMouseEvent", {
      type: "mouseMoved",
      x,
      y
    })
    await this.send("Input.dispatchMouseEvent", {
      type: "mousePressed",
      x,
      y,
      button: "left",
      clickCount: 1
    })
    await this.send("Input.dispatchMouseEvent", {
      type: "mouseReleased",
      x,
      y,
      button: "left",
      clickCount: 1
    })
  }

  async clickSelector(selector: string): Promise<boolean> {
    const escaped = JSON.stringify(selector)
    const rect = await this.evaluate<{ x: number; y: number } | null>(
      `(() => {
        const el = document.querySelector(${escaped});
        if (!el) return null;
        el.scrollIntoView({ behavior: "instant", block: "center", inline: "center" });
        const r = el.getBoundingClientRect();
        if (r.width <= 0 || r.height <= 0) return null;
        return { x: r.left + r.width / 2, y: r.top + r.height / 2 };
      })()`
    )
    if (!rect) return false
    await this.clickPoint(rect.x, rect.y)
    return true
  }

  async pressEnter(): Promise<void> {
    await this.send("Input.dispatchKeyEvent", {
      type: "keyDown",
      key: "Enter",
      code: "Enter",
      windowsVirtualKeyCode: 13,
      nativeVirtualKeyCode: 13
    })
    await this.send("Input.dispatchKeyEvent", {
      type: "keyUp",
      key: "Enter",
      code: "Enter",
      windowsVirtualKeyCode: 13,
      nativeVirtualKeyCode: 13
    })
  }

  async typeText(text: string, submit = false): Promise<void> {
    await this.send("Input.insertText", { text })
    if (submit) {
      await new Promise((r) => setTimeout(r, 80))
      await this.pressEnter()
    }
  }

  async typeIntoSelector(selector: string, text: string, submit = false): Promise<boolean> {
    const clicked = await this.clickSelector(selector)
    if (!clicked) return false
    await new Promise((r) => setTimeout(r, 80))
    // Select all existing text and replace cleanly
    const escaped = JSON.stringify(selector)
    await this.evaluate(
      `(() => {
        const el = document.querySelector(${escaped});
        if (el && "value" in el) {
          el.focus();
          el.value = "";
        }
      })()`
    )
    await this.typeText(text, submit)
    return true
  }

  async scrollBy(deltaY: number): Promise<void> {
    await this.evaluate(`window.scrollBy({ top: ${deltaY}, behavior: "smooth" })`)
  }

  async captureAxTreeSnapshot(limit = 60): Promise<CdpIndexedElement[]> {
    const axRes = await this.send<{ nodes?: any[] }>("Accessibility.getFullAXTree", { depth: 8 })
    const nodes = axRes.nodes || []
    const candidates: Array<{ role: string; name: string; value?: string | undefined; backendDOMNodeId: number }> = []

    for (const node of nodes) {
      if (node.ignored) continue
      const role = String(node.role?.value || "").toLowerCase()
      if (!INTERACTIVE_ROLES.has(role)) continue
      const name = String(node.name?.value || "").trim()
      const backendDOMNodeId = Number(node.backendDOMNodeId || 0)
      if (!backendDOMNodeId) continue
      if (!name && role !== "textbox" && role !== "searchbox") continue
      candidates.push({
        role,
        name: name.slice(0, 100),
        value: node.value?.value ? String(node.value.value).slice(0, 80) : undefined,
        backendDOMNodeId
      })
      if (candidates.length >= limit * 2) break
    }

    const results: CdpIndexedElement[] = []
    for (const c of candidates) {
      if (results.length >= limit) break
      try {
        const boxRes = await this.send<{ model?: { content?: number[] } }>("DOM.getBoxModel", {
          backendNodeId: c.backendDOMNodeId
        })
        const pts = boxRes.model?.content
        if (!pts || pts.length < 8) continue
        const x1 = pts[0] ?? 0
        const y1 = pts[1] ?? 0
        const x2 = pts[4] ?? 0
        const y2 = pts[5] ?? 0
        const width = Math.round(x2 - x1)
        const height = Math.round(y2 - y1)
        if (width < 4 || height < 4) continue
        results.push({
          index: results.length + 1,
          role: c.role,
          name: c.name,
          value: c.value,
          backendDOMNodeId: c.backendDOMNodeId,
          x: Math.round(x1 + width / 2),
          y: Math.round(y1 + height / 2),
          width,
          height
        })
      } catch {
        // Off-screen or detached node — skip
      }
    }
    return results
  }

  async clickIndexedElement(el: CdpIndexedElement): Promise<void> {
    if (el.backendDOMNodeId) {
      try {
        await this.send("DOM.scrollIntoViewIfNeeded", { backendNodeId: el.backendDOMNodeId })
        const boxRes = await this.send<{ model?: { content?: number[] } }>("DOM.getBoxModel", {
          backendNodeId: el.backendDOMNodeId
        })
        const pts = boxRes.model?.content
        if (pts && pts.length >= 8) {
          const cx = Math.round(((pts[0] ?? 0) + (pts[4] ?? 0)) / 2)
          const cy = Math.round(((pts[1] ?? 0) + (pts[5] ?? 0)) / 2)
          await this.clickPoint(cx, cy)
          return
        }
      } catch {
        // Fallback to cached coordinates
      }
    }
    await this.clickPoint(el.x, el.y)
  }

  async extractReadableText(maxChars = 2200): Promise<ReadablePageContent> {
    return this.evaluate<ReadablePageContent>(
      `(() => {
        const title = document.title || "";
        const url = window.location.href || "";
        const headings = Array.from(document.querySelectorAll("h1, h2, h3"))
          .map((h) => (h.innerText || "").trim())
          .filter((t) => t.length > 0)
          .slice(0, 8);
        const mainEl = document.querySelector("main, article, [role='main']") || document.body;
        const raw = (mainEl ? mainEl.innerText : "") || "";
        const cleaned = raw.replace(/\\s+/g, " ").trim().slice(0, ${maxChars});
        return { title, url, headings, summaryText: cleaned };
      })()`
    )
  }
}
