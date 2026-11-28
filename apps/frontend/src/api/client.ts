export const API_BASE = import.meta.env.VITE_API_BASE_URL ?? "http://127.0.0.1:8000/api/v1";

export interface HealthResponse {
  status: string;
  service: string;
  engine_version: string;
  db_ok: boolean;
  redis_ok: boolean;
  storage_ok: boolean;
}

export interface ProjectSummary {
  id: string;
  workspace_id: string;
  name: string;
  system_family: string;
  description: string;
}

export interface ModelSummary {
  model_definition_id: string;
  model_version_id: string;
  name: string;
  family: string;
  version: string;
  spec_sha256: string;
  is_active: boolean;
}

export interface DatasetSummary {
  dataset_id: string;
  parent_dataset_id: string | null;
  name: string;
  sampling_rate_hz: number;
  row_count: number;
  noise_estimate: number | null;
  sha256_checksum: string;
  preprocessing_history: string[];
}

export interface HypothesisSummary {
  code: string;
  error_class: string;
  description: string;
  posterior_probability: number;
  is_identifiable: boolean;
}

export interface DiagnosisResponse {
  id: string;
  status: "identified" | "ambiguous" | "unknown" | "inconclusive" | "solver_failed";
  causal_confidence:
    | "plausible_explanation"
    | "experimentally_verified_cause"
    | "unsupported_open_set";
  top_hypothesis_code: string | null;
  discrepancy_report: {
    discrepancy_detected: boolean;
    severity: string;
    onset_time_s: number | null;
    triggered_checks: string[];
    metrics: Record<string, number | null>;
  };
  warnings: string[];
  provenance: Record<string, unknown>;
  hypotheses: HypothesisSummary[];
}

export interface RecommendationSummary {
  id: string;
  experiment_code: string;
  description: string;
  cost: number;
  strategy: string;
}

export interface RegressionSummary {
  id: string;
  case_code: string;
  status: string;
  last_result: Record<string, unknown> | null;
}

export async function apiFetch<T>(
  path: string,
  token?: string,
  init?: RequestInit,
): Promise<T> {
  const headers = new Headers(init?.headers);
  if (token) {
    headers.set("Authorization", `Bearer ${token}`);
  }
  if (init?.body && !(init.body instanceof FormData) && !headers.has("Content-Type")) {
    headers.set("Content-Type", "application/json");
  }
  const res = await fetch(`${API_BASE}${path}`, { ...init, headers });
  if (!res.ok) {
    const text = await res.text();
    throw new Error(`HTTP ${res.status}: ${text}`);
  }
  return (await res.json()) as T;
}
