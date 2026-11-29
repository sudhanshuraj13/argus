/**
 * IndexedDomAgent.ts
 *
 * Page-Agent-style compact DOM snapshotter and React/SPA-safe executor
 * designed to run directly in active tabs via chrome.scripting.executeScript.
 */

export interface IndexedElementInfo {
  id: number
  tag: string
  role: string
  label: string
  href?: string | undefined
}

export interface PageSnapshot {
  url: string
  title: string
  summary: string
  elements: IndexedElementInfo[]
}

export interface PageActionCommand {
  kind: "click" | "type" | "scroll" | "extract"
  elementId?: number | undefined
  text?: string | undefined
  submit?: boolean | undefined
  direction?: "up" | "down" | undefined
}

export interface PageActionResult {
  ok: boolean
  message: string
  summary?: string | undefined
}

/**
 * Self-contained DOM snapshot function serialized by chrome.scripting.executeScript.
 * Must NOT reference external module closures.
 */
export function captureIndexedDomInPage(maxElements = 60): PageSnapshot {
  const selector = [
    "a[href]",
    "button",
    "input:not([type='hidden'])",
    "textarea",
    "select",
    "[role='button']",
    "[role='link']",
    "[role='textbox']",
    "[contenteditable='true']"
  ].join(",")

  const nodes = Array.from(document.querySelectorAll<HTMLElement>(selector))
  const elements: IndexedElementInfo[] = []
  let nextId = 1

  for (const el of nodes) {
    if (nextId > maxElements) break
    const rect = el.getBoundingClientRect()
    const style = window.getComputedStyle(el)
    if (
      rect.width < 4 ||
      rect.height < 4 ||
      style.visibility === "hidden" ||
      style.display === "none"
    ) {
      continue
    }

    const id = nextId++
    el.setAttribute("data-argus-id", String(id))

    const rawText = (
      el.getAttribute("aria-label") ||
      el.getAttribute("placeholder") ||
      el.getAttribute("title") ||
      (el as HTMLInputElement).value ||
      el.innerText ||
      el.textContent ||
      ""
    )
      .replace(/\s+/g, " ")
      .trim()
      .slice(0, 120)

    const tag = el.tagName.toLowerCase()
    const role = el.getAttribute("role") || (tag === "input" ? (el as HTMLInputElement).type || "text" : tag)
    if (!rawText && tag !== "input" && tag !== "textarea") {
      continue
    }

    elements.push({
      id,
      tag,
      role,
      label: rawText || `(${role})`,
      href: tag === "a" ? (el as HTMLAnchorElement).href : undefined
    })
  }

  const mainNode = document.querySelector("main") || document.body
  const summary = (mainNode?.innerText || "")
    .replace(/\s+/g, " ")
    .trim()
    .slice(0, 900)

  return {
    url: window.location.href,
    title: document.title || "",
    summary,
    elements
  }
}

/**
 * Self-contained DOM action executor serialized by chrome.scripting.executeScript.
 * Must NOT reference external module closures.
 */
export function executeIndexedActionInPage(action: PageActionCommand): PageActionResult {
  if (action.kind === "scroll") {
    const delta = action.direction === "up" ? -window.innerHeight * 0.8 : window.innerHeight * 0.8
    window.scrollBy({ top: delta, behavior: "smooth" })
    return { ok: true, message: `Scrolled ${action.direction ?? "down"}.` }
  }

  if (action.kind === "extract") {
    const mainNode = document.querySelector("main") || document.body
    const summary = (mainNode?.innerText || "").replace(/\s+/g, " ").trim().slice(0, 900)
    return { ok: true, message: "Extracted page summary.", summary }
  }

  if (!action.elementId) {
    return { ok: false, message: `Action '${action.kind}' requires an elementId.` }
  }

  const target = document.querySelector<HTMLElement>(`[data-argus-id="${action.elementId}"]`)
  if (!target) {
    return { ok: false, message: `Element [${action.elementId}] is no longer on the page.` }
  }

  target.scrollIntoView({ block: "center", behavior: "instant" as ScrollBehavior })

  if (action.kind === "click") {
    target.focus()
    target.click()
    return { ok: true, message: `Clicked element [${action.elementId}].` }
  }

  if (action.kind === "type") {
    const value = action.text ?? ""
    target.focus()

    if (target.isContentEditable) {
      target.textContent = value
      target.dispatchEvent(new InputEvent("input", { bubbles: true, data: value }))
    } else if (target instanceof HTMLInputElement || target instanceof HTMLTextAreaElement) {
      const proto = target instanceof HTMLTextAreaElement ? HTMLTextAreaElement.prototype : HTMLInputElement.prototype
      const setter = Object.getOwnPropertyDescriptor(proto, "value")?.set
      if (setter) {
        setter.call(target, value)
      } else {
        target.value = value
      }
      target.dispatchEvent(new Event("input", { bubbles: true }))
      target.dispatchEvent(new Event("change", { bubbles: true }))
    }

    if (action.submit) {
      target.dispatchEvent(new KeyboardEvent("keydown", { key: "Enter", code: "Enter", keyCode: 13, bubbles: true }))
      target.dispatchEvent(new KeyboardEvent("keyup", { key: "Enter", code: "Enter", keyCode: 13, bubbles: true }))
      target.closest("form")?.requestSubmit()
    }
    return { ok: true, message: `Typed "${value}" into element [${action.elementId}].` }
  }

  return { ok: false, message: `Unsupported action kind.` }
}
