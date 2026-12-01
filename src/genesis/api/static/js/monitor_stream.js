/**
 * Project Genesis // AURA - Live Telemetry & Artifact Stream Client
 */
export class MonitorStreamClient {
  constructor({ onSnapshot, onArtifacts, onConnectionChange }) {
    this.onSnapshot = onSnapshot;
    this.onArtifacts = onArtifacts;
    this.onConnectionChange = onConnectionChange;
    this.eventSource = null;
    this.latestSnapshot = null;
    this.latestArtifacts = null;
    this.state = "connecting";
    this._refreshTimer = null;
  }

  start() {
    this.connectSSE();
    this.refreshAll();
    // Periodic refresh for elapsed timers & artifacts
    this._refreshTimer = setInterval(() => {
      if (this.latestSnapshot && this.onSnapshot) {
        this.onSnapshot(this.latestSnapshot);
      }
    }, 2000);
  }

  setState(nextState) {
    this.state = nextState;
    if (this.onConnectionChange) {
      this.onConnectionChange(nextState);
    }
  }

  connectSSE() {
    if (this.eventSource) return;
    this.setState("connecting");
    try {
      this.eventSource = new EventSource("/api/live/stream");
      this.eventSource.onopen = () => {
        this.setState("connected");
      };
      this.eventSource.addEventListener("snapshot", (e) => {
        try {
          this.setState("connected");
          this.latestSnapshot = JSON.parse(e.data);
          if (this.onSnapshot) this.onSnapshot(this.latestSnapshot);
        } catch (_) {}
      });

      const liveEventTypes = [
        "mission_started",
        "mission_completed",
        "group_started",
        "group_completed",
        "agent_spawned",
        "agent_working",
        "agent_terminated",
        "job_started",
        "job_completed",
        "job_failed",
        "skill_synthesized",
      ];
      liveEventTypes.forEach((evtType) => {
        this.eventSource.addEventListener(evtType, async () => {
          this.setState("connected");
          await this.fetchSnapshot();
          await this.fetchArtifacts();
        });
      });

      this.eventSource.onerror = () => {
        this.setState("reconnecting");
        if (this.eventSource) {
          this.eventSource.close();
          this.eventSource = null;
        }
        setTimeout(() => this.connectSSE(), 5000);
      };
    } catch (_) {
      this.setState("reconnecting");
    }
  }

  async refreshAll() {
    await Promise.all([this.fetchSnapshot(), this.fetchArtifacts()]);
  }

  async fetchSnapshot() {
    try {
      const res = await fetch("/api/live/status?limit=60");
      if (res.status === 401) {
        window.location.href = "/login";
        return;
      }
      if (!res.ok) return;
      this.latestSnapshot = await res.json();
      if (this.onSnapshot) this.onSnapshot(this.latestSnapshot);
    } catch (_) {}
  }

  async fetchArtifacts() {
    try {
      const res = await fetch("/api/artifacts?limit=30");
      if (!res.ok) return;
      this.latestArtifacts = await res.json();
      if (this.onArtifacts) this.onArtifacts(this.latestArtifacts);
    } catch (_) {}
  }
}
