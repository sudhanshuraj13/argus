/**
 * BackendBridge.ts
 *
 * Real-time WebSocket bridge (/voice/ws) connecting the Chrome Extension with
 * RaspberryPiBackend, with automatic reconnect, connection status tracking,
 * and HTTP fallback for progress and blind-first voice confirmation.
 */

export interface PendingTask {
  task_id: string
  command: string
  status: string
}

export interface PendingTaskResponse {
  ok: boolean
  task: PendingTask | null
}

export type PiConnectionState = "disconnected" | "connecting" | "connected"

export const PI_STATUS_STORAGE_KEY = "argus.piConnectionStatus"

export class BackendBridge {
  private isRunning = false
  private timerId: ReturnType<typeof setTimeout> | null = null
  private pingTimerId: ReturnType<typeof setInterval> | null = null
  private ws: WebSocket | null = null
  private reconnectDelayMs = 1000
  private backendUrl: string
  private state: PiConnectionState = "disconnected"
  private statusListener: ((state: PiConnectionState, url: string) => void) | null = null

  constructor(
    backendUrl: string = "http://127.0.0.1:8000",
    private readonly pollIntervalMs: number = 5000
  ) {
    this.backendUrl = this.normalizeUrl(backendUrl)
  }

  onStatusChange(listener: (state: PiConnectionState, url: string) => void): void {
    this.statusListener = listener
  }

  setBackendUrl(url: string): void {
    const next = this.normalizeUrl(url)
    if (next === this.backendUrl) return
    this.backendUrl = next
    this.reconnectDelayMs = 1000
    if (this.isRunning) {
      this.closeSocket()
      this.connectWebSocket()
    }
  }

  getBackendUrl(): string {
    return this.backendUrl
  }

  getConnectionState(): PiConnectionState {
    return this.state
  }

  private updateState(next: PiConnectionState): void {
    this.state = next
    if (globalThis.chrome?.storage?.local) {
      void chrome.storage.local.set({
        [PI_STATUS_STORAGE_KEY]: { state: next, backendUrl: this.backendUrl, updatedAt: Date.now() }
      })
    }
    this.statusListener?.(next, this.backendUrl)
  }

  private normalizeUrl(url: string): string {
    return (url || "http://127.0.0.1:8000").trim().replace(/\/+$/, "")
  }

  private toWsUrl(httpUrl: string): string {
    if (httpUrl.startsWith("https://")) return `wss://${httpUrl.slice(8)}/voice/ws`
    if (httpUrl.startsWith("http://")) return `ws://${httpUrl.slice(7)}/voice/ws`
    return `ws://${httpUrl}/voice/ws`
  }

  async testConnection(url?: string): Promise<boolean> {
    const target = this.normalizeUrl(url ?? this.backendUrl)
    try {
      const res = await fetch(`${target}/health`, { signal: AbortSignal.timeout(4000) })
      return res.ok
    } catch {
      return false
    }
  }

  startPolling(onCommandReceived: (task: PendingTask) => Promise<string>): void {
    this.savedExecutor = onCommandReceived
    if (this.isRunning) {
      this.ensureConnected()
      return
    }
    this.isRunning = true
    this.connectWebSocket(onCommandReceived)
  }

  ensureConnected(): void {
    if (!this.isRunning || !this.savedExecutor) return
    if (!this.ws || this.ws.readyState === WebSocket.CLOSED || this.ws.readyState === WebSocket.CLOSING) {
      void this.pollHttpOnce()
      this.connectWebSocket()
    } else if (this.ws.readyState === WebSocket.OPEN) {
      try {
        this.ws.send(JSON.stringify({ type: "ping" }))
      } catch {
        this.closeSocket()
        this.connectWebSocket()
      }
    }
  }

  private savedExecutor: ((task: PendingTask) => Promise<string>) | null = null

  private connectWebSocket(onCommandReceived?: (task: PendingTask) => Promise<string>): void {
    if (onCommandReceived) {
      this.savedExecutor = onCommandReceived
    }
    if (!this.isRunning || !this.savedExecutor) return
    this.closeSocket()
    this.updateState("connecting")

    try {
      const ws = new WebSocket(this.toWsUrl(this.backendUrl))
      this.ws = ws

      ws.onopen = () => {
        this.reconnectDelayMs = 1000
        this.updateState("connected")
        if (this.pingTimerId) clearInterval(this.pingTimerId)
        this.pingTimerId = setInterval(() => {
          if (this.ws === ws && ws.readyState === WebSocket.OPEN) {
            try {
              ws.send(JSON.stringify({ type: "ping" }))
            } catch {
              ws.close()
            }
          }
        }, 20000)
      }

      ws.onmessage = (event) => {
        try {
          const msg = JSON.parse(String(event.data || "{}")) as { type?: string; task?: PendingTask }
          if (msg.type === "task" && msg.task && this.savedExecutor) {
            void this.handleTask(msg.task, this.savedExecutor)
          }
        } catch {
          // Ignore malformed frame
        }
      }

      ws.onerror = () => {
        ws.close()
      }

      ws.onclose = () => {
        if (this.ws === ws) {
          this.ws = null
        }
        if (!this.isRunning) {
          this.updateState("disconnected")
          return
        }
        this.updateState("disconnected")
        const delay = this.reconnectDelayMs
        this.reconnectDelayMs = Math.min(10000, this.reconnectDelayMs * 2)
        this.timerId = setTimeout(() => {
          void this.pollHttpOnce()
          this.connectWebSocket()
        }, delay)
      }
    } catch {
      this.updateState("disconnected")
      this.timerId = setTimeout(() => {
        void this.pollHttpOnce()
        this.connectWebSocket()
      }, this.pollIntervalMs)
    }
  }

  private async pollHttpOnce(): Promise<void> {
    if (!this.savedExecutor) return
    try {
      const response = await fetch(`${this.backendUrl}/voice/pending`, { signal: AbortSignal.timeout(3000) })
      if (response.ok) {
        const data: PendingTaskResponse = await response.json()
        if (data.ok && data.task) {
          await this.handleTask(data.task, this.savedExecutor)
        }
      }
    } catch {
      // Backend unreachable
    }
  }

  private closeSocket(): void {
    if (this.timerId) {
      clearTimeout(this.timerId)
      this.timerId = null
    }
    if (this.pingTimerId) {
      clearInterval(this.pingTimerId)
      this.pingTimerId = null
    }
    if (this.ws) {
      try {
        this.ws.onclose = null
        this.ws.close()
      } catch {
        // Ignore close errors
      }
      this.ws = null
    }
  }

  stopPolling(): void {
    this.isRunning = false
    this.closeSocket()
    this.updateState("disconnected")
  }

  async reportProgress(taskId: string, step: string, speak = false): Promise<void> {
    if (this.ws && this.ws.readyState === WebSocket.OPEN) {
      this.ws.send(JSON.stringify({ type: "progress", task_id: taskId, step, speak }))
      return
    }
    try {
      await fetch(`${this.backendUrl}/voice/progress`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ task_id: taskId, step, speak })
      })
    } catch {
      // Non-fatal
    }
  }

  async requestConfirmation(taskId: string, prompt: string, timeoutMs = 45000): Promise<boolean> {
    const req = await fetch(`${this.backendUrl}/voice/confirm/request`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ task_id: taskId, prompt })
    })
    if (!req.ok) {
      throw new Error("Could not request voice confirmation from ARGUS backend.")
    }

    const deadline = Date.now() + timeoutMs
    while (Date.now() < deadline) {
      await new Promise((resolve) => setTimeout(resolve, 1000))
      try {
        const res = await fetch(`${this.backendUrl}/voice/confirm/status/${encodeURIComponent(taskId)}`)
        if (!res.ok) continue
        const data = (await res.json()) as { confirmation_approved?: boolean | null; status?: string }
        if (typeof data.confirmation_approved === "boolean") {
          return data.confirmation_approved
        }
        if (data.status === "cancelled") {
          return false
        }
      } catch {
        // Retry until deadline
      }
    }
    return false
  }

  private async handleTask(
    task: PendingTask,
    executor: (task: PendingTask) => Promise<string>
  ): Promise<void> {
    try {
      const resultText = await executor(task)
      await this.sendResult(task.task_id, true, resultText, null)
    } catch (err) {
      const errorMessage = err instanceof Error ? err.message : String(err)
      await this.sendResult(task.task_id, false, null, errorMessage)
    }
  }

  private async sendResult(
    taskId: string,
    ok: boolean,
    result: string | null,
    error: string | null
  ): Promise<void> {
    if (this.ws && this.ws.readyState === WebSocket.OPEN) {
      this.ws.send(JSON.stringify({ type: "result", task_id: taskId, ok, result, error }))
      return
    }
    try {
      await fetch(`${this.backendUrl}/voice/result`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          task_id: taskId,
          ok,
          result,
          error
        })
      })
    } catch (err) {
      console.error("[BackendBridge] Failed to post result back to RaspberryPiBackend:", err)
    }
  }
}
