export const API_BASE = import.meta.env.VITE_API_BASE_URL ?? "http://localhost:8000/api/v1";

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

export async function apiFetch<T>(
  path: string,
  token?: string,
  init?: RequestInit,
): Promise<T> {
  const headers = new Headers(init?.headers);
  if (token) {
    headers.set("Authorization", `Bearer ${token}`);
  }
  const res = await fetch(`${API_BASE}${path}`, { ...init, headers });
  if (!res.ok) {
    const text = await res.text();
    throw new Error(`HTTP ${res.status}: ${text}`);
  }
  return (await res.json()) as T;
}
