import { useCallback, useEffect, useState } from "react";
import {
  API_BASE,
  apiFetch,
  type DatasetSummary,
  type DiagnosisResponse,
  type HealthResponse,
  type ModelSummary,
  type ProjectSummary,
  type RecommendationSummary,
  type RegressionSummary,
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
  const [banner, setBanner] = useState<string | null>(null);

  // Auth & Workspace state
  const [email, setEmail] = useState("researcher@axiomforge.io");
  const [password, setPassword] = useState("AxiomForge123!");
  const [fullName, setFullName] = useState("Lead Researcher");
  const [token, setToken] = useState<string>(() => sessionStorage.getItem("axiomforge_token") ?? "");
  const [workspaceId, setWorkspaceId] = useState<string>("");
  const [projects, setProjects] = useState<ProjectSummary[]>([]);
  const [activeProject, setActiveProject] = useState<ProjectSummary | null>(null);
  const [newProjName, setNewProjName] = useState("MSD Friction Investigation");
  const [newProjFamily, setNewProjFamily] = useState("mass_spring_damper");

  // Project entities
  const [models, setModels] = useState<ModelSummary[]>([]);
  const [selectedModelId, setSelectedModelId] = useState<string>("");
  const [datasets, setDatasets] = useState<DatasetSummary[]>([]);
  const [selectedDatasetId, setSelectedDatasetId] = useState<string>("");
  const [regressions, setRegressions] = useState<RegressionSummary[]>([]);

  // Model Studio & Simulation Preview
  const [paramM, setParamM] = useState(2.0);
  const [paramC, setParamC] = useState(0.4);
  const [paramK, setParamK] = useState(8.0);
  const [previewDisplacement, setPreviewDisplacement] = useState(0.0);
  const [simPreview, setSimPreview] = useState<{ time: number[]; position: number[] } | null>(null);

  // Data Lab
  const [uploadFile, setUploadFile] = useState<File | null>(null);
  const [datasetPreview, setDatasetPreview] = useState<{
    time: number[];
    position: number[];
  } | null>(null);

  // Investigation & Experiment Design & Repair
  const [diagnosis, setDiagnosis] = useState<DiagnosisResponse | null>(null);
  const [recommendations, setRecommendations] = useState<RecommendationSummary[]>([]);
  const [repairId, setRepairId] = useState<string>("");
  const [repairStatus, setRepairStatus] = useState<string>("");
  const [busy, setBusy] = useState(false);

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

  const refreshProjectData = useCallback(
    async (projId: string, authTok: string) => {
      const [mList, dList, diagList, regList] = await Promise.all([
        apiFetch<ModelSummary[]>(`/projects/${projId}/models`, authTok),
        apiFetch<DatasetSummary[]>(`/projects/${projId}/datasets`, authTok),
        apiFetch<Array<{ id: string }>>(`/projects/${projId}/diagnoses`, authTok),
        apiFetch<RegressionSummary[]>(`/projects/${projId}/regressions`, authTok),
      ]);
      setModels(mList);
      if (mList.length > 0 && !selectedModelId) setSelectedModelId(mList[0].model_version_id);
      setDatasets(dList);
      if (dList.length > 0 && !selectedDatasetId) setSelectedDatasetId(dList[0].dataset_id);
      setRegressions(regList);
      if (diagList.length > 0) {
        const full = await apiFetch<DiagnosisResponse>(`/diagnoses/${diagList[0].id}`, authTok);
        setDiagnosis(full);
      }
    },
    [selectedModelId, selectedDatasetId],
  );

  const handleAuth = async (mode: "register" | "login") => {
    setBusy(true);
    setBanner(null);
    try {
      if (mode === "register") {
        await apiFetch("/auth/register", undefined, {
          method: "POST",
          body: JSON.stringify({ email, full_name: fullName, password }),
        });
      }
      const loginRes = await apiFetch<{ access_token: string }>("/auth/login", undefined, {
        method: "POST",
        body: JSON.stringify({ email, password }),
      });
      const tok = loginRes.access_token;
      sessionStorage.setItem("axiomforge_token", tok);
      setToken(tok);
      const ws = await apiFetch<Array<{ id: string }>>("/workspaces", tok);
      if (ws.length > 0) {
        setWorkspaceId(ws[0].id);
        const projs = await apiFetch<ProjectSummary[]>(`/workspaces/${ws[0].id}/projects`, tok);
        setProjects(projs);
        if (projs.length > 0) {
          setActiveProject(projs[0]);
          await refreshProjectData(projs[0].id, tok);
        }
      }
      setBanner(`Authenticated as ${email}`);
    } catch (err) {
      setBanner(err instanceof Error ? err.message : "Auth failed");
    } finally {
      setBusy(false);
    }
  };

  const handleSignOut = () => {
    sessionStorage.removeItem("axiomforge_token");
    setToken("");
    setWorkspaceId("");
    setProjects([]);
    setActiveProject(null);
    setDiagnosis(null);
    setBanner("Signed out.");
  };

  const handleExecuteExperiment = async (recId: string) => {
    if (!token || !diagnosis || !activeProject) return;
    setBusy(true);
    try {
      const execRes = await apiFetch<{ dataset_id: string; experiment_code: string }>(
        `/diagnoses/${diagnosis.id}/design/${recId}/execute`,
        token,
        { method: "POST" },
      );
      await apiFetch(`/diagnoses/${diagnosis.id}/continue?dataset_id=${execRes.dataset_id}`, token, {
        method: "POST",
      });
      const updated = await apiFetch<DiagnosisResponse>(`/diagnoses/${diagnosis.id}`, token);
      setDiagnosis(updated);
      await refreshProjectData(activeProject.id, token);
      setBanner(
        `Executed '${execRes.experiment_code}' and updated CADI diagnosis (${updated.causal_confidence}).`,
      );
    } catch (err) {
      setBanner(err instanceof Error ? err.message : "Experiment execution failed");
    } finally {
      setBusy(false);
    }
  };

  const handleCreateAndRunRegression = async () => {
    if (!token || !activeProject || models.length === 0) return;
    setBusy(true);
    try {
      const caseCode = `reg_${Date.now()}`;
      const created = await apiFetch<{ id: string }>(
        `/projects/${activeProject.id}/regressions`,
        token,
        {
          method: "POST",
          body: JSON.stringify({
            case: {
              case_id: caseCode,
              family: activeProject.system_family,
              fault: {
                fault_id: "coulomb_reg",
                error_class: "structural_error",
                true_hypothesis_id: "H2",
                include_coulomb_friction: true,
                parameter_overrides: { Fc: 0.65, vs: 0.05 },
              },
              excitation: { kind: "step", amplitude: 2.5 },
              t_span: [0.0, 4.0],
              dt: 0.02,
              noise_std: 0.005,
              seed: 42,
            },
          }),
        },
      );
      const nomId = models[models.length - 1].model_version_id;
      const repId = models[0].model_version_id;
      await apiFetch(`/regressions/${created.id}/run`, token, {
        method: "POST",
        body: JSON.stringify({
          nominal_model_version_id: nomId,
          repaired_model_version_id: repId,
        }),
      });
      await refreshProjectData(activeProject.id, token);
      setBanner(`Executed regression case ${caseCode}`);
    } catch (err) {
      setBanner(err instanceof Error ? err.message : "Regression run failed");
    } finally {
      setBusy(false);
    }
  };

  const handleExportReport = async () => {
    if (!token || !diagnosis) return;
    try {
      const rep = await apiFetch<Record<string, unknown>>(
        `/diagnoses/${diagnosis.id}/report`,
        token,
      );
      const blob = new Blob([JSON.stringify(rep, null, 2)], { type: "application/json" });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = `axiomforge_report_${diagnosis.id.slice(0, 8)}.json`;
      a.click();
      URL.revokeObjectURL(url);
    } catch (err) {
      setBanner(err instanceof Error ? err.message : "Report export failed");
    }
  };

  const handleCreateProject = async () => {
    if (!token || !workspaceId) return;
    setBusy(true);
    try {
      const proj = await apiFetch<ProjectSummary>(`/workspaces/${workspaceId}/projects`, token, {
        method: "POST",
        body: JSON.stringify({
          name: newProjName,
          system_family: newProjFamily,
          description: "CADI diagnostic investigation project",
        }),
      });
      setProjects((prev) => [proj, ...prev]);
      setActiveProject(proj);
      await refreshProjectData(proj.id, token);
      setBanner(`Created project '${proj.name}'`);
    } catch (err) {
      setBanner(err instanceof Error ? err.message : "Create project failed");
    } finally {
      setBusy(false);
    }
  };

  const handleCreateModel = async () => {
    if (!token || !activeProject) return;
    setBusy(true);
    try {
      const overrides =
        activeProject.system_family === "mass_spring_damper"
          ? { m: paramM, c: paramC, k: paramK }
          : {};
      const res = await apiFetch<{ model_version_id: string }>(
        `/projects/${activeProject.id}/models`,
        token,
        {
          method: "POST",
          body: JSON.stringify({
            name: `${activeProject.system_family}_candidate`,
            family: activeProject.system_family,
            parameter_overrides: overrides,
            version: `1.0.${models.length}`,
          }),
        },
      );
      setSelectedModelId(res.model_version_id);
      await refreshProjectData(activeProject.id, token);
      setBanner(`Committed model version ${res.model_version_id.slice(0, 8)}`);
    } catch (err) {
      setBanner(err instanceof Error ? err.message : "Model creation failed");
    } finally {
      setBusy(false);
    }
  };

  const handleSimulatePreview = async () => {
    if (!token || !selectedModelId) return;
    setBusy(true);
    try {
      const res = await apiFetch<{ time: number[]; position: number[] }>(
        `/models/${selectedModelId}/simulate`,
        token,
        {
          method: "POST",
          body: JSON.stringify({
            excitation: { kind: "step", amplitude: 2.5 },
            t_span: [0.0, 4.0],
            dt: 0.02,
            seed: 42,
          }),
        },
      );
      setSimPreview({ time: res.time, position: res.position });
      if (res.position.length > 0) {
        setPreviewDisplacement(res.position[Math.floor(res.position.length / 4)]);
      }
    } catch (err) {
      setBanner(err instanceof Error ? err.message : "Simulation failed");
    } finally {
      setBusy(false);
    }
  };

  const handleUploadDataset = async () => {
    if (!token || !activeProject || !uploadFile) return;
    setBusy(true);
    try {
      const form = new FormData();
      form.append("name", uploadFile.name.replace(/\.csv$/i, ""));
      form.append("position_unit", activeProject.system_family === "mass_spring_damper" ? "m" : "rad");
      form.append("input_unit", activeProject.system_family === "dc_motor" ? "V" : "N");
      form.append("file", uploadFile);
      const res = await apiFetch<{ dataset_id: string }>(`/projects/${activeProject.id}/datasets/upload`, token, {
        method: "POST",
        body: form,
      });
      setSelectedDatasetId(res.dataset_id);
      const prev = await apiFetch<{ time: number[]; position: number[] }>(
        `/datasets/${res.dataset_id}/preview`,
        token,
      );
      setDatasetPreview(prev);
      await refreshProjectData(activeProject.id, token);
      setBanner(`Uploaded dataset ${res.dataset_id.slice(0, 8)}`);
    } catch (err) {
      setBanner(err instanceof Error ? err.message : "Upload failed");
    } finally {
      setBusy(false);
    }
  };

  const handleDeriveDataset = async (dsId: string) => {
    if (!token || !activeProject) return;
    setBusy(true);
    try {
      await apiFetch(`/datasets/${dsId}/derive`, token, {
        method: "POST",
        body: JSON.stringify({ name: `derived_${Date.now()}`, detrend_bias: true }),
      });
      await refreshProjectData(activeProject.id, token);
      setBanner("Created traceable derived dataset (raw parent preserved).");
    } catch (err) {
      setBanner(err instanceof Error ? err.message : "Derive failed");
    } finally {
      setBusy(false);
    }
  };

  const handleRunDiagnosis = async () => {
    if (!token || !activeProject || !selectedModelId || !selectedDatasetId) return;
    setBusy(true);
    try {
      const startRes = await apiFetch<{ result: { diagnosis_id: string } }>(
        `/projects/${activeProject.id}/diagnoses/start`,
        token,
        {
          method: "POST",
          body: JSON.stringify({
            model_version_id: selectedModelId,
            dataset_id: selectedDatasetId,
            excitation: { kind: "step", amplitude: 2.5 },
            seed: 42,
          }),
        },
      );
      const full = await apiFetch<DiagnosisResponse>(
        `/diagnoses/${startRes.result.diagnosis_id}`,
        token,
      );
      setDiagnosis(full);
      const prev = await apiFetch<{ time: number[]; position: number[] }>(
        `/datasets/${selectedDatasetId}/preview`,
        token,
      );
      setDatasetPreview(prev);
      setBanner(`CADI diagnosis completed: ${full.status.toUpperCase()}`);
    } catch (err) {
      setBanner(err instanceof Error ? err.message : "Diagnosis failed");
    } finally {
      setBusy(false);
    }
  };

  const handleRecommendExperiments = async () => {
    if (!token || !diagnosis) return;
    setBusy(true);
    try {
      const recs = await apiFetch<RecommendationSummary[]>(
        `/diagnoses/${diagnosis.id}/design/recommend`,
        token,
        { method: "POST" },
      );
      setRecommendations(recs);
    } catch (err) {
      setBanner(err instanceof Error ? err.message : "Experiment recommendation failed");
    } finally {
      setBusy(false);
    }
  };

  const handleProposeRepair = async () => {
    if (!token || !diagnosis) return;
    setBusy(true);
    try {
      const res = await apiFetch<{ repair_id: string; approval_status: string }>(
        `/diagnoses/${diagnosis.id}/repairs`,
        token,
        {
          method: "POST",
          body: JSON.stringify({
            hypothesis_code: diagnosis.top_hypothesis_code ?? "H2",
            parameter_overrides: { Fc: 0.65 },
          }),
        },
      );
      setRepairId(res.repair_id);
      setRepairStatus(res.approval_status);
      setBanner(`Repair proposal ${res.repair_id.slice(0, 8)} created (pending human review).`);
    } catch (err) {
      setBanner(err instanceof Error ? err.message : "Repair proposal failed");
    } finally {
      setBusy(false);
    }
  };

  const handleReviewRepair = async (approve: boolean) => {
    if (!token || !repairId) return;
    setBusy(true);
    try {
      const res = await apiFetch<{ approval_status: string }>(`/repairs/${repairId}/review`, token, {
        method: "POST",
        body: JSON.stringify({ approve, note: approve ? "Approved in Validation Lab" : "Rejected" }),
      });
      setRepairStatus(res.approval_status);
    } catch (err) {
      setBanner(err instanceof Error ? err.message : "Review failed");
    } finally {
      setBusy(false);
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
          {activeProject && (
            <span className="px-2 py-1 rounded bg-[#0B1220] border border-slate-700 text-[#38BDF8] font-mono">
              {activeProject.name} ({activeProject.system_family})
            </span>
          )}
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

      {banner && (
        <div className="bg-[#111D30] border-b border-slate-800 px-6 py-2 text-xs font-mono text-[#38BDF8] flex justify-between">
          <span>{banner}</span>
          <button type="button" onClick={() => setBanner(null)} className="text-slate-400">
            dismiss
          </button>
        </div>
      )}

      <div className="flex flex-1">
        <nav aria-label="Primary" className="w-56 border-r border-slate-800 bg-[#111D30] p-3 space-y-1">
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
                  label="PostgreSQL / DB"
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
                  label="Projects Loaded"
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
              <h2 className="text-base font-semibold">Authentication & Workspace Projects</h2>
              <div className="bg-[#111D30] border border-slate-800 rounded p-4 space-y-3 text-xs">
                <div className="grid grid-cols-1 md:grid-cols-3 gap-2">
                  <input
                    value={email}
                    onChange={(e) => setEmail(e.target.value)}
                    placeholder="Email"
                    className="bg-[#0B1220] border border-slate-700 rounded px-3 py-1.5 font-mono"
                  />
                  <input
                    value={fullName}
                    onChange={(e) => setFullName(e.target.value)}
                    placeholder="Full Name"
                    className="bg-[#0B1220] border border-slate-700 rounded px-3 py-1.5"
                  />
                  <input
                    type="password"
                    value={password}
                    onChange={(e) => setPassword(e.target.value)}
                    placeholder="Password"
                    className="bg-[#0B1220] border border-slate-700 rounded px-3 py-1.5 font-mono"
                  />
                </div>
                <div className="flex gap-2">
                  <button
                    type="button"
                    disabled={busy}
                    onClick={() => void handleAuth("register")}
                    className="px-3 py-1.5 rounded bg-[#0D9488] font-semibold"
                  >
                    Register & Sign In
                  </button>
                  <button
                    type="button"
                    disabled={busy}
                    onClick={() => void handleAuth("login")}
                    className="px-3 py-1.5 rounded bg-[#38BDF8] text-[#0B1220] font-semibold"
                  >
                    Sign In
                  </button>
                  {token && (
                    <button
                      type="button"
                      onClick={handleSignOut}
                      className="px-3 py-1.5 rounded bg-slate-800 text-slate-200 font-semibold"
                    >
                      Sign Out
                    </button>
                  )}
                </div>
              </div>

              {token && (
                <div className="bg-[#111D30] border border-slate-800 rounded p-4 space-y-3 text-xs">
                  <h3 className="font-semibold text-slate-200">Create Diagnostic Project</h3>
                  <div className="flex gap-2">
                    <input
                      value={newProjName}
                      onChange={(e) => setNewProjName(e.target.value)}
                      className="flex-1 bg-[#0B1220] border border-slate-700 rounded px-3 py-1.5"
                    />
                    <select
                      value={newProjFamily}
                      onChange={(e) => setNewProjFamily(e.target.value)}
                      className="bg-[#0B1220] border border-slate-700 rounded px-2 py-1.5 font-mono"
                    >
                      <option value="mass_spring_damper">mass_spring_damper</option>
                      <option value="nonlinear_pendulum">nonlinear_pendulum</option>
                      <option value="dc_motor">dc_motor</option>
                    </select>
                    <button
                      type="button"
                      disabled={busy}
                      onClick={() => void handleCreateProject()}
                      className="px-3 py-1.5 rounded bg-[#0D9488] font-semibold"
                    >
                      Create Project
                    </button>
                  </div>
                  <ul className="space-y-1.5">
                    {projects.map((p) => (
                      <li key={p.id}>
                        <button
                          type="button"
                          onClick={() => {
                            setActiveProject(p);
                            void refreshProjectData(p.id, token);
                          }}
                          className={`w-full text-left p-2 rounded border flex justify-between ${
                            activeProject?.id === p.id
                              ? "bg-[#0D9488]/20 border-[#0D9488]"
                              : "bg-[#0B1220] border-slate-800"
                          }`}
                        >
                          <span className="font-semibold">{p.name}</span>
                          <span className="font-mono text-[#38BDF8]">{p.system_family}</span>
                        </button>
                      </li>
                    ))}
                  </ul>
                </div>
              )}
            </section>
          )}

          {activeScreen === "model_studio" && (
            <section className="space-y-4">
              <h2 className="text-base font-semibold">Model Studio & 3D Physical Schematic</h2>
              <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
                <div className="bg-[#111D30] border border-slate-800 rounded p-4 space-y-3 text-xs">
                  <div className="grid grid-cols-3 gap-2">
                    <label className="space-y-1">
                      <span className="text-slate-400">Mass m (kg)</span>
                      <input
                        type="number"
                        step="0.1"
                        value={paramM}
                        onChange={(e) => setParamM(Number(e.target.value))}
                        className="w-full bg-[#0B1220] border border-slate-700 rounded px-2 py-1 font-mono"
                      />
                    </label>
                    <label className="space-y-1">
                      <span className="text-slate-400">Damping c (N·s/m)</span>
                      <input
                        type="number"
                        step="0.1"
                        value={paramC}
                        onChange={(e) => setParamC(Number(e.target.value))}
                        className="w-full bg-[#0B1220] border border-slate-700 rounded px-2 py-1 font-mono"
                      />
                    </label>
                    <label className="space-y-1">
                      <span className="text-slate-400">Stiffness k (N/m)</span>
                      <input
                        type="number"
                        step="0.5"
                        value={paramK}
                        onChange={(e) => setParamK(Number(e.target.value))}
                        className="w-full bg-[#0B1220] border border-slate-700 rounded px-2 py-1 font-mono"
                      />
                    </label>
                  </div>
                  <div className="flex gap-2">
                    <button
                      type="button"
                      disabled={!token || !activeProject || busy}
                      onClick={() => void handleCreateModel()}
                      className="px-3 py-1.5 rounded bg-[#0D9488] font-semibold disabled:opacity-40"
                    >
                      Commit Model Version
                    </button>
                    <button
                      type="button"
                      disabled={!token || !selectedModelId || busy}
                      onClick={() => void handleSimulatePreview()}
                      className="px-3 py-1.5 rounded bg-[#38BDF8] text-[#0B1220] font-semibold disabled:opacity-40"
                    >
                      Simulate Preview
                    </button>
                  </div>
                  <label className="block space-y-1">
                    <span className="text-slate-400">3D Displacement Preview</span>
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
                </div>
                <div className="bg-[#111D30] border border-slate-800 rounded p-4">
                  <PhysicsPreview3D
                    family={activeProject?.system_family ?? "mass_spring_damper"}
                    displacement={previewDisplacement}
                  />
                </div>
              </div>
              {simPreview && (
                <TrajectoryPlot
                  title="Model Studio Preview Simulation"
                  time={simPreview.time}
                  simulated={simPreview.position}
                  yUnit={activeProject?.system_family === "mass_spring_damper" ? "m" : "rad"}
                />
              )}
            </section>
          )}

          {activeScreen === "data_lab" && (
            <section className="space-y-4">
              <h2 className="text-base font-semibold">Data Laboratory (Traceable Lineage)</h2>
              <div className="bg-[#111D30] border border-slate-800 rounded p-4 space-y-3 text-xs">
                <div className="flex items-center gap-3">
                  <input
                    type="file"
                    accept=".csv"
                    onChange={(e) => setUploadFile(e.target.files?.[0] ?? null)}
                    className="text-xs"
                  />
                  <button
                    type="button"
                    disabled={!token || !activeProject || !uploadFile || busy}
                    onClick={() => void handleUploadDataset()}
                    className="px-3 py-1.5 rounded bg-[#0D9488] font-semibold disabled:opacity-40"
                  >
                    Upload CSV (time,input,position)
                  </button>
                </div>
                <div className="space-y-2">
                  {datasets.map((ds) => (
                    <div
                      key={ds.dataset_id}
                      className="p-2.5 rounded bg-[#0B1220] border border-slate-800 flex items-center justify-between"
                    >
                      <div>
                        <span className="font-semibold">{ds.name}</span>{" "}
                        <span className="font-mono text-slate-400">
                          ({ds.row_count} rows @ {ds.sampling_rate_hz.toFixed(1)} Hz, σ≈
                          {ds.noise_estimate?.toFixed(4) ?? "n/a"})
                        </span>
                        <div className="text-[11px] text-[#38BDF8] font-mono">
                          Lineage: {ds.preprocessing_history.join(" → ")}
                        </div>
                      </div>
                      <button
                        type="button"
                        onClick={() => void handleDeriveDataset(ds.dataset_id)}
                        className="px-2.5 py-1 rounded bg-slate-800 hover:bg-slate-700"
                      >
                        Derive (Detrend Bias)
                      </button>
                    </div>
                  ))}
                </div>
              </div>
              {datasetPreview && (
                <TrajectoryPlot
                  title="Uploaded Observation Channel"
                  time={datasetPreview.time}
                  simulated={datasetPreview.position}
                  yUnit="m"
                />
              )}
            </section>
          )}

          {activeScreen === "investigation" && (
            <section className="space-y-4">
              <div className="flex items-center justify-between">
                <h2 className="text-base font-semibold">Investigation Centre (CADI)</h2>
                <span className="text-xs px-2.5 py-1 rounded bg-[#F59E0B]/20 text-[#F59E0B] border border-[#F59E0B]/40 font-mono">
                  {diagnosis
                    ? `${diagnosis.status.toUpperCase()} (${diagnosis.causal_confidence})`
                    : "AWAITING RUN"}
                </span>
              </div>
              <div className="bg-[#111D30] border border-slate-800 rounded p-4 flex flex-wrap gap-3 items-center text-xs">
                <select
                  value={selectedModelId}
                  onChange={(e) => setSelectedModelId(e.target.value)}
                  className="bg-[#0B1220] border border-slate-700 rounded px-2 py-1.5 font-mono"
                >
                  <option value="">Select Model Version</option>
                  {models.map((m) => (
                    <option key={m.model_version_id} value={m.model_version_id}>
                      {m.name} v{m.version}
                    </option>
                  ))}
                </select>
                <select
                  value={selectedDatasetId}
                  onChange={(e) => setSelectedDatasetId(e.target.value)}
                  className="bg-[#0B1220] border border-slate-700 rounded px-2 py-1.5 font-mono"
                >
                  <option value="">Select Dataset</option>
                  {datasets.map((d) => (
                    <option key={d.dataset_id} value={d.dataset_id}>
                      {d.name}
                    </option>
                  ))}
                </select>
                <button
                  type="button"
                  disabled={!token || !selectedModelId || !selectedDatasetId || busy}
                  onClick={() => void handleRunDiagnosis()}
                  className="px-3 py-1.5 rounded bg-[#0D9488] font-semibold disabled:opacity-40"
                >
                  {busy ? "Running CADI..." : "Run CADI Investigation"}
                </button>
              </div>

              {diagnosis && (
                <div className="space-y-4">
                  <div className="grid grid-cols-2 md:grid-cols-4 gap-3 text-xs font-mono">
                    <MetricCard
                      label="RMSE"
                      value={Number(diagnosis.discrepancy_report.metrics.rmse ?? 0).toFixed(4)}
                      ok={!diagnosis.discrepancy_report.discrepancy_detected}
                    />
                    <MetricCard
                      label="MAE"
                      value={Number(diagnosis.discrepancy_report.metrics.mae ?? 0).toFixed(4)}
                      ok={!diagnosis.discrepancy_report.discrepancy_detected}
                    />
                    <MetricCard
                      label="CUSUM Onset (s)"
                      value={
                        diagnosis.discrepancy_report.onset_time_s !== null
                          ? diagnosis.discrepancy_report.onset_time_s.toFixed(2)
                          : "none"
                      }
                      ok={diagnosis.discrepancy_report.onset_time_s === null}
                    />
                    <MetricCard
                      label="Severity"
                      value={diagnosis.discrepancy_report.severity}
                      ok={diagnosis.discrepancy_report.severity === "none"}
                    />
                  </div>
                  <div className="bg-[#111D30] border border-slate-800 rounded p-4 text-xs space-y-2">
                    <div className="font-semibold text-[#38BDF8]">
                      Hypothesis Posterior Ranking (Top: {diagnosis.top_hypothesis_code ?? "None"})
                    </div>
                    {diagnosis.hypotheses.map((h) => (
                      <div
                        key={h.code}
                        className="flex justify-between items-center bg-[#0B1220] p-2 rounded border border-slate-800 font-mono"
                      >
                        <span>
                          {h.code} ({h.error_class}) — {h.description}
                        </span>
                        <span className="text-[#0D9488]">
                          P={(h.posterior_probability * 100).toFixed(1)}%{" "}
                          {!h.is_identifiable ? "[CONFOUNDED]" : ""}
                        </span>
                      </div>
                    ))}
                  </div>
                </div>
              )}

              <TrajectoryPlot
                title="Observed vs Simulated Trajectory"
                time={datasetPreview?.time ?? simPreview?.time ?? [0, 1]}
                observed={datasetPreview?.position}
                simulated={simPreview?.position ?? datasetPreview?.position ?? [0, 0]}
                yUnit="m"
              />
              {datasetPreview &&
                simPreview &&
                datasetPreview.position.length === simPreview.position.length && (
                  <TrajectoryPlot
                    title="Residual r_t = y_obs - y_sim"
                    time={datasetPreview.time}
                    simulated={datasetPreview.position.map((y, i) => y - simPreview.position[i])}
                    yUnit="m"
                  />
                )}
            </section>
          )}

          {activeScreen === "experiment_designer" && (
            <section className="space-y-4 bg-[#111D30] border border-slate-800 rounded p-5 text-xs">
              <div className="flex justify-between items-center">
                <h2 className="text-base font-semibold">
                  Experiment Designer (Expected Decision-Risk Reduction)
                </h2>
                <button
                  type="button"
                  disabled={!token || !diagnosis || busy}
                  onClick={() => void handleRecommendExperiments()}
                  className="px-3 py-1.5 rounded bg-[#0D9488] font-semibold disabled:opacity-40"
                >
                  Recommend Discriminating Experiments
                </button>
              </div>
              <p className="font-mono text-slate-300">
                a* = argmax_a (R(D) - E[R(D ∪ (a, y_a))]) / (C(a) + ε)
              </p>
              {recommendations.map((r) => (
                <div
                  key={r.id}
                  className="p-3 rounded bg-[#0B1220] border border-slate-800 flex justify-between items-center gap-3"
                >
                  <div>
                    <div className="font-semibold text-[#38BDF8]">{r.experiment_code}</div>
                    <div className="text-slate-400">{r.description}</div>
                  </div>
                  <div className="flex items-center gap-3">
                    <span className="font-mono text-[#0D9488]">Cost: {r.cost.toFixed(2)}</span>
                    <button
                      type="button"
                      disabled={busy}
                      onClick={() => void handleExecuteExperiment(r.id)}
                      className="px-2.5 py-1 rounded bg-[#38BDF8] text-[#0B1220] font-semibold"
                    >
                      Execute Virtually
                    </button>
                  </div>
                </div>
              ))}
            </section>
          )}

          {activeScreen === "model_versions" && (
            <section className="space-y-3 bg-[#111D30] border border-slate-800 rounded p-5 text-xs">
              <h2 className="text-base font-semibold">Immutable Model Versions</h2>
              {models.map((m) => (
                <div
                  key={m.model_version_id}
                  className="p-3 rounded bg-[#0B1220] border border-slate-800 flex justify-between font-mono"
                >
                  <span>
                    {m.name} v{m.version} ({m.family})
                  </span>
                  <span className="text-slate-400">SHA256: {m.spec_sha256.slice(0, 16)}...</span>
                </div>
              ))}
            </section>
          )}

          {activeScreen === "validation_lab" && (
            <section className="space-y-4 bg-[#111D30] border border-slate-800 rounded p-5 text-xs">
              <h2 className="text-base font-semibold">Validation & Regression Lab</h2>
              <div className="flex gap-2">
                <button
                  type="button"
                  disabled={!token || !diagnosis || busy}
                  onClick={() => void handleProposeRepair()}
                  className="px-3 py-1.5 rounded bg-[#0D9488] font-semibold disabled:opacity-40"
                >
                  Propose Model Repair
                </button>
                <button
                  type="button"
                  disabled={!token || !activeProject || models.length === 0 || busy}
                  onClick={() => void handleCreateAndRunRegression()}
                  className="px-3 py-1.5 rounded bg-slate-800 hover:bg-slate-700 font-semibold disabled:opacity-40"
                >
                  Run Regression Case
                </button>
                {repairId && (
                  <>
                    <button
                      type="button"
                      onClick={() => void handleReviewRepair(true)}
                      className="px-3 py-1.5 rounded bg-[#38BDF8] text-[#0B1220] font-semibold"
                    >
                      Approve Repair (Human Review)
                    </button>
                    <button
                      type="button"
                      onClick={() => void handleReviewRepair(false)}
                      className="px-3 py-1.5 rounded bg-[#EF4444] font-semibold"
                    >
                      Reject
                    </button>
                  </>
                )}
              </div>
              {repairStatus && (
                <p className="font-mono text-[#38BDF8]">Repair Approval Status: {repairStatus}</p>
              )}
              <div className="space-y-2">
                {regressions.map((rg) => (
                  <div
                    key={rg.id}
                    className="p-2 rounded bg-[#0B1220] border border-slate-800 font-mono flex justify-between"
                  >
                    <span>{rg.case_code}</span>
                    <span>{rg.status}</span>
                  </div>
                ))}
              </div>
            </section>
          )}

          {activeScreen === "reports" && (
            <section className="space-y-4">
              <div className="flex justify-between items-center">
                <h2 className="text-base font-semibold">Scientific Investigation Report</h2>
                <button
                  type="button"
                  disabled={!token || !diagnosis}
                  onClick={() => void handleExportReport()}
                  className="px-3 py-1.5 rounded bg-[#0D9488] text-xs font-semibold disabled:opacity-40"
                >
                  Export JSON Report
                </button>
              </div>
              <ReportView diagnosis={diagnosis} />
            </section>
          )}

          {activeScreen === "settings" && (
            <section className="space-y-3 bg-[#111D30] border border-slate-800 rounded p-5 text-xs">
              <h2 className="text-base font-semibold">Workspace Security & Audit Settings</h2>
              <p className="text-slate-300">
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
