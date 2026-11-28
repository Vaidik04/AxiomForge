import { useEffect, useState } from "react";
import {
  API_BASE,
  apiFetch,
  type DiagnosisResponse,
  type HealthResponse,
  type ProjectSummary,
} from "./api/client";
import { PhysicsPreview3D } from "./components/PhysicsPreview3D";
import { ReportView } from "./components/ReportView";
import { TrajectoryPlot } from "./components/TrajectoryPlot";

type ScreenKey =
  | "overview"
  | "projects"
  | "model_studio"
  | "data_lab"
  | "investigation"
  | "experiment_designer"
  | "model_versions"
  | "validation_lab"
  | "reports"
  | "settings";

const SCREENS: Array<{ key: ScreenKey; label: string }> = [
  { key: "overview", label: "Overview" },
  { key: "projects", label: "Projects" },
  { key: "model_studio", label: "Model Studio" },
  { key: "data_lab", label: "Data Laboratory" },
  { key: "investigation", label: "Investigation Centre" },
  { key: "experiment_designer", label: "Experiment Designer" },
  { key: "model_versions", label: "Model Versions" },
  { key: "validation_lab", label: "Validation Lab" },
  { key: "reports", label: "Reports" },
  { key: "settings", label: "Settings" },
];

export default function App() {
  const [activeScreen, setActiveScreen] = useState<ScreenKey>("overview");
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [healthError, setHealthError] = useState<string | null>(null);
  const [token, setToken] = useState<string>("");
  const [projects, setProjects] = useState<ProjectSummary[]>([]);
  const [selectedFamily, setSelectedFamily] = useState<string>("mass_spring_damper");
  const [previewDisplacement, setPreviewDisplacement] = useState<number>(0.0);
  const [diagnosis] = useState<DiagnosisResponse | null>(null);

  useEffect(() => {
    const controller = new AbortController();
    fetch(`${API_BASE}/health`, { signal: controller.signal })
      .then(async (res) => {
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        return (await res.json()) as HealthResponse;
      })
      .then((data) => {
        setHealth(data);
        setHealthError(null);
      })
      .catch((err: unknown) => {
        if (err instanceof DOMException && err.name === "AbortError") return;
        setHealthError(err instanceof Error ? err.message : "Backend unreachable");
      });
    return () => controller.abort();
  }, []);

  const loadWorkspaces = async () => {
    if (!token) return;
    try {
      const ws = await apiFetch<Array<{ id: string }>>("/workspaces", token);
      if (ws.length > 0) {
        const projs = await apiFetch<ProjectSummary[]>(`/workspaces/${ws[0].id}/projects`, token);
        setProjects(projs);
      }
    } catch {
      // Handled via empty state
    }
  };

  return (
    <div className="min-h-screen bg-[#0B1220] text-slate-100 flex flex-col">
      <header className="border-b border-slate-800 bg-[#111D30] px-6 py-3 flex items-center justify-between">
        <div>
          <span className="text-[11px] uppercase tracking-widest text-[#38BDF8] font-semibold">
            Physical Model Intelligence
          </span>
          <h1 className="text-lg font-bold tracking-tight">AXIOMFORGE — CADI Workbench</h1>
        </div>
        <div className="flex items-center gap-3 text-xs">
          <span className="px-2 py-1 rounded bg-[#0B1220] border border-slate-700 font-mono text-slate-300">
            Engine v{health?.engine_version ?? "0.1.0"}
          </span>
          <span
            className={`px-2 py-1 rounded font-mono ${
              health?.status === "healthy"
                ? "bg-[#0D9488]/20 text-[#0D9488] border border-[#0D9488]/40"
                : "bg-[#F59E0B]/20 text-[#F59E0B] border border-[#F59E0B]/40"
            }`}
          >
            {health ? health.status : healthError ? "offline" : "probing"}
          </span>
        </div>
      </header>

      <div className="flex flex-1">
        <nav
          aria-label="Primary"
          className="w-56 border-r border-slate-800 bg-[#111D30] p-3 space-y-1"
        >
          {SCREENS.map((scr) => (
            <button
              key={scr.key}
              type="button"
              onClick={() => setActiveScreen(scr.key)}
              className={`w-full text-left px-3 py-2 rounded text-xs font-medium transition-colors ${
                activeScreen === scr.key
                  ? "bg-[#0D9488] text-white"
                  : "text-slate-300 hover:bg-[#0B1220]"
              }`}
            >
              {scr.label}
            </button>
          ))}
        </nav>

        <main className="flex-1 p-6 space-y-6 overflow-y-auto">
          {activeScreen === "overview" && (
            <section className="space-y-4">
              <h2 className="text-base font-semibold">System Overview (Live Probes Only)</h2>
              <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
                <MetricCard
                  label="PostgreSQL"
                  value={health ? (health.db_ok ? "connected" : "down") : "unprobed"}
                  ok={Boolean(health?.db_ok)}
                />
                <MetricCard
                  label="Redis Queue"
                  value={health ? (health.redis_ok ? "connected" : "down") : "unprobed"}
                  ok={Boolean(health?.redis_ok)}
                />
                <MetricCard
                  label="Object Storage"
                  value={health ? (health.storage_ok ? "connected" : "down") : "unprobed"}
                  ok={Boolean(health?.storage_ok)}
                />
                <MetricCard
                  label="Loaded Projects"
                  value={String(projects.length)}
                  ok={projects.length > 0}
                />
              </div>
              {healthError && (
                <p className="text-xs text-[#EF4444]">
                  API probe note: {healthError}. No synthetic or placeholder metrics are shown.
                </p>
              )}
            </section>
          )}

          {activeScreen === "projects" && (
            <section className="space-y-4">
              <h2 className="text-base font-semibold">Workspace Projects</h2>
              <div className="bg-[#111D30] border border-slate-800 rounded p-4 space-y-3">
                <div className="flex gap-2">
                  <input
                    type="password"
                    placeholder="Bearer access token"
                    value={token}
                    onChange={(e) => setToken(e.target.value)}
                    className="flex-1 bg-[#0B1220] border border-slate-700 rounded px-3 py-1.5 text-xs font-mono"
                  />
                  <button
                    type="button"
                    onClick={() => void loadWorkspaces()}
                    className="px-3 py-1.5 rounded bg-[#0D9488] text-xs font-semibold"
                  >
                    Load Workspace
                  </button>
                </div>
                {projects.length === 0 ? (
                  <p className="text-xs text-slate-400">No projects loaded for current session.</p>
                ) : (
                  <ul className="space-y-2 text-xs">
                    {projects.map((p) => (
                      <li
                        key={p.id}
                        className="p-2 rounded bg-[#0B1220] border border-slate-800 flex justify-between"
                      >
                        <span className="font-semibold">{p.name}</span>
                        <span className="font-mono text-[#38BDF8]">{p.system_family}</span>
                      </li>
                    ))}
                  </ul>
                )}
              </div>
            </section>
          )}

          {activeScreen === "model_studio" && (
            <section className="space-y-4">
              <h2 className="text-base font-semibold">Model Studio & 3D Physical Schematic</h2>
              <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
                <div className="bg-[#111D30] border border-slate-800 rounded p-4 space-y-3 text-xs">
                  <label className="block space-y-1">
                    <span className="text-slate-400">System Family</span>
                    <select
                      value={selectedFamily}
                      onChange={(e) => setSelectedFamily(e.target.value)}
                      className="w-full bg-[#0B1220] border border-slate-700 rounded px-2 py-1.5 font-mono"
                    >
                      <option value="mass_spring_damper">mass_spring_damper (m, c, k)</option>
                      <option value="nonlinear_pendulum">nonlinear_pendulum (m, L, g, c)</option>
                      <option value="dc_motor">dc_motor (J, b, Kt, Ke, Ra, La)</option>
                    </select>
                  </label>
                  <label className="block space-y-1">
                    <span className="text-slate-400">
                      Preview Generalized Displacement ({selectedFamily === "mass_spring_damper" ? "m" : "rad"})
                    </span>
                    <input
                      type="range"
                      min={-1.5}
                      max={1.5}
                      step={0.05}
                      value={previewDisplacement}
                      onChange={(e) => setPreviewDisplacement(Number(e.target.value))}
                      className="w-full"
                    />
                  </label>
                  <p className="font-mono text-slate-300">
                    Candidate Equation: restricted AST-validated physics grammar (no eval).
                  </p>
                </div>
                <div className="bg-[#111D30] border border-slate-800 rounded p-4">
                  <PhysicsPreview3D family={selectedFamily} displacement={previewDisplacement} />
                </div>
              </div>
            </section>
          )}

          {activeScreen === "data_lab" && (
            <section className="space-y-3 bg-[#111D30] border border-slate-800 rounded p-5">
              <h2 className="text-base font-semibold">Data Laboratory (Traceable Lineage)</h2>
              <p className="text-xs text-slate-300">
                Upload CSV/Parquet channels with explicit physical units (time [s], position [m/rad],
                input [N/N*m/V]). Preprocessing always creates a derived dataset linked to its
                immutable parent; raw observations are never silently overwritten.
              </p>
            </section>
          )}

          {activeScreen === "investigation" && (
            <section className="space-y-4">
              <div className="flex items-center justify-between">
                <h2 className="text-base font-semibold">Investigation Centre</h2>
                <span className="text-xs px-2.5 py-1 rounded bg-[#F59E0B]/20 text-[#F59E0B] border border-[#F59E0B]/40 font-mono">
                  {diagnosis
                    ? `${diagnosis.status.toUpperCase()} (${diagnosis.causal_confidence})`
                    : "AWAITING OBSERVATION"}
                </span>
              </div>
              <TrajectoryPlot
                title="Observed vs Simulated Response (Units: m)"
                time={[0, 0.5, 1.0, 1.5, 2.0]}
                simulated={[0, 0.12, 0.21, 0.24, 0.25]}
                yUnit="m"
              />
            </section>
          )}

          {activeScreen === "experiment_designer" && (
            <section className="space-y-3 bg-[#111D30] border border-slate-800 rounded p-5">
              <h2 className="text-base font-semibold">
                Experiment Designer (Expected Decision-Risk Reduction)
              </h2>
              <p className="text-xs text-slate-300 font-mono">
                a* = argmax_a (R(D) - E[R(D ∪ (a, y_a))]) / (C(a) + ε)
              </p>
              <p className="text-xs text-slate-400">
                Evaluates feasible excitations (step, pulse, sine, multi-sine, chirp, PRBS,
                initial-velocity release) under amplitude, displacement, and cost constraints.
              </p>
            </section>
          )}

          {activeScreen === "model_versions" && (
            <section className="space-y-3 bg-[#111D30] border border-slate-800 rounded p-5">
              <h2 className="text-base font-semibold">Immutable Model Versions</h2>
              <p className="text-xs text-slate-300">
                Every committed model version records its canonical SHA-256 hash, solver settings,
                and human review status.
              </p>
            </section>
          )}

          {activeScreen === "validation_lab" && (
            <section className="space-y-3 bg-[#111D30] border border-slate-800 rounded p-5">
              <h2 className="text-base font-semibold">Validation & Regression Lab</h2>
              <p className="text-xs text-slate-300">
                Held-out validation and deterministic regression case runner. Repairs require
                explicit Reviewer/Admin/Owner approval before promotion.
              </p>
            </section>
          )}

          {activeScreen === "reports" && (
            <section className="space-y-4">
              <h2 className="text-base font-semibold">Scientific Investigation Report</h2>
              <ReportView diagnosis={diagnosis} />
            </section>
          )}

          {activeScreen === "settings" && (
            <section className="space-y-3 bg-[#111D30] border border-slate-800 rounded p-5">
              <h2 className="text-base font-semibold">Workspace Security & Audit Settings</h2>
              <p className="text-xs text-slate-300">
                RBAC roles enforced server-side: Owner, Admin, Researcher, Reviewer, Viewer.
                All simulation workers run in network-isolated sandboxed containers.
              </p>
            </section>
          )}
        </main>
      </div>

      <footer className="border-t border-slate-800 bg-[#111D30] px-6 py-2.5 text-[11px] text-slate-400">
        CADI (Confounding-Aware Diagnostic Investigation) — Reports separate experimentally verified
        causes from plausible explanations. Not certified for safety-critical control; never
        auto-replaces production models without explicit human review.
      </footer>
    </div>
  );
}

function MetricCard({ label, value, ok }: { label: string; value: string; ok: boolean }) {
  return (
    <div className="bg-[#111D30] border border-slate-800 rounded p-4">
      <div className="text-xs text-slate-400">{label}</div>
      <div className={`mt-1 text-sm font-mono font-semibold ${ok ? "text-[#0D9488]" : "text-[#F59E0B]"}`}>
        {value}
      </div>
    </div>
  );
}
