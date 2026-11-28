import { useEffect, useState } from "react";

interface HealthResponse {
  status: string;
  service: string;
  engine_version: string;
  db_ok: boolean;
  redis_ok: boolean;
  storage_ok: boolean;
}

const API_BASE = import.meta.env.VITE_API_BASE_URL ?? "http://localhost:8000/api/v1";

export default function App() {
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    const controller = new AbortController();
    fetch(`${API_BASE}/health`, { signal: controller.signal })
      .then(async (res) => {
        if (!res.ok) {
          throw new Error(`HTTP ${res.status}`);
        }
        return (await res.json()) as HealthResponse;
      })
      .then((data) => {
        setHealth(data);
        setError(null);
      })
      .catch((err: unknown) => {
        if (err instanceof DOMException && err.name === "AbortError") {
          return;
        }
        setError(err instanceof Error ? err.message : "Backend unreachable");
      });
    return () => controller.abort();
  }, []);

  return (
    <main className="min-h-screen bg-[#0B1220] text-slate-100 p-8">
      <div className="max-w-4xl mx-auto space-y-6">
        <header className="border-b border-slate-800 pb-4 flex items-center justify-between">
          <div>
            <p className="text-xs uppercase tracking-widest text-[#38BDF8] font-semibold">
              Physical Model Intelligence
            </p>
            <h1 className="text-2xl font-bold mt-1">AXIOMFORGE — CADI Diagnostic Platform</h1>
          </div>
          <span className="text-xs px-2.5 py-1 rounded bg-[#111D30] border border-slate-700 text-slate-300">
            Phase 0 Foundation
          </span>
        </header>

        <section className="bg-[#111D30] border border-slate-800 rounded-lg p-6 space-y-4">
          <h2 className="text-sm font-semibold uppercase tracking-wider text-slate-300">
            Live Backend Dependency Status
          </h2>
          {error ? (
            <p className="text-sm text-[#EF4444]">
              Backend probe failed ({error}). Start the API stack to inspect live dependency checks.
            </p>
          ) : health ? (
            <div className="grid grid-cols-2 sm:grid-cols-4 gap-4 text-sm">
              <StatusTile label="API Status" ok={health.status === "healthy"} value={health.status} />
              <StatusTile label="PostgreSQL" ok={health.db_ok} value={health.db_ok ? "connected" : "down"} />
              <StatusTile label="Redis" ok={health.redis_ok} value={health.redis_ok ? "connected" : "down"} />
              <StatusTile label="Object Storage" ok={health.storage_ok} value={health.storage_ok ? "connected" : "down"} />
            </div>
          ) : (
            <p className="text-sm text-slate-400">Querying {API_BASE}/health...</p>
          )}
        </section>

        <footer className="text-xs text-slate-400 border-t border-slate-800 pt-4">
          Scientific Notice: AXIOMFORGE investigates simulation discrepancies via CADI
          (Confounding-Aware Diagnostic Investigation). It is not certified for safety-critical
          control and never auto-replaces a production model without explicit human review.
        </footer>
      </div>
    </main>
  );
}

function StatusTile({ label, ok, value }: { label: string; ok: boolean; value: string }) {
  return (
    <div className="bg-[#0B1220] border border-slate-800 rounded p-3">
      <div className="text-xs text-slate-400">{label}</div>
      <div className={`mt-1 font-mono font-semibold ${ok ? "text-[#0D9488]" : "text-[#F59E0B]"}`}>
        {value}
      </div>
    </div>
  );
}
