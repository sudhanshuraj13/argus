/**
 * SitePlaybooks.ts
 *
 * Fast, deterministic multi-step workflows for YouTube, Amazon, Flipkart, Gmail,
 * and blind-first page reading, with mandatory voice confirmation before purchases or emails.
 */

export type PlaybookKind = "youtube_play" | "amazon_shop" | "flipkart_shop" | "gmail_compose" | "read_page"

export interface ParsedPlaybook {
  kind: PlaybookKind
  query: string
  recipient?: string | undefined
  subject?: string | undefined
  body?: string | undefined
  autoBuyIntent?: boolean | undefined
}

export function matchSitePlaybook(rawCommand: string): ParsedPlaybook | null {
  const cmd = (rawCommand || "").trim()
  const lower = cmd.toLowerCase()

  if (/^(what('?s| is) on (this|the|my) (page|screen)|read (this |the |my )?(page|screen|webpage)|summarize (this |the |my )?(page|screen))/.test(lower)) {
    return { kind: "read_page", query: cmd }
  }

  // YouTube: "play kesariya on youtube", "youtube lo-fi beats"
  const ytMatch = cmd.match(/(?:play|search|watch|listen(?:\s+to)?)\s+(.+?)\s+(?:on|in)\s+youtube\b/i)
    || cmd.match(/^youtube\s+(.+)$/i)
  if (ytMatch && ytMatch[1]) {
    return { kind: "youtube_play", query: ytMatch[1].trim() }
  }

  // Amazon: "order colgate toothpaste on amazon", "search wireless mouse on amazon"
  const amzMatch = cmd.match(/(?:order|buy|purchase|shop(?:\s+for)?|search(?:\s+for)?|find)\s+(.+?)\s+(?:on|from|in)\s+amazon\b/i)
  if (amzMatch && amzMatch[1]) {
    return {
      kind: "amazon_shop",
      query: amzMatch[1].trim(),
      autoBuyIntent: /\b(order|buy|purchase)\b/i.test(lower)
    }
  }

  // Flipkart: "order shoes on flipkart", "search phone on flipkart"
  const fkMatch = cmd.match(/(?:order|buy|purchase|shop(?:\s+for)?|search(?:\s+for)?|find)\s+(.+?)\s+(?:on|from|in)\s+flipkart\b/i)
  if (fkMatch && fkMatch[1]) {
    return {
      kind: "flipkart_shop",
      query: fkMatch[1].trim(),
      autoBuyIntent: /\b(order|buy|purchase)\b/i.test(lower)
    }
  }

  // Gmail: "send email to rahul@gmail.com saying I am late", "email john about meeting"
  const mailMatch = cmd.match(/(?:send\s+(?:an\s+)?e?mail\s+to|e?mail)\s+([^\s]+@[^\s]+|[a-zA-Z0-9._-]+)(?:\s+(?:saying|about|that|with\s+message|:)\s+(.+))?$/i)
  if (mailMatch && mailMatch[1]) {
    const recipient = mailMatch[1].trim()
    const body = (mailMatch[2] || "").trim()
    return {
      kind: "gmail_compose",
      query: cmd,
      recipient,
      subject: body ? body.slice(0, 48) : "Message from ARGUS",
      body
    }
  }

  return null
}
