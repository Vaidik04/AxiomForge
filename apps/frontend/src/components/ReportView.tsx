import type { DiagnosisResponse } from "../api/client";

interface ReportViewProps {
  diagnosis: DiagnosisResponse | null;
}

export function ReportView({ diagnosis }: ReportViewProps) {
  const sections: Array<{ title: string; body: string }> = [
    {
      title: "1. Executive Summary",
      body: diagnosis
        ? `Status: ${diagnosis.status.toUpperCase()} | Top Hypothesis: ${diagnosis.top_hypothesis_code ?? "None"} | Causal Basis: ${diagnosis.causal_confidence}`
        : "No investigation loaded yet. Run or select a diagnosis in Investigation Centre.",
    },
    {
      title: "2. Original Candidate Model",
      body: "Declarative nominal ODE specification with versioned SHA-256 provenance.",
    },
    {
      title: "3. Reference Dataset & Lineage",
      body: "Parquet-backed observation channels with explicit sampling rate, physical units, and preprocessing history.",
    },
    {
      title: "4. Discrepancy Analysis (Cause-Neutral)",
      body: diagnosis
        ? `Detected: ${diagnosis.discrepancy_report.discrepancy_detected} | Severity: ${diagnosis.discrepancy_report.severity} | Checks: ${diagnosis.discrepancy_report.triggered_checks.join(", ") || "none"}`
        : "Pending discrepancy analysis.",
    },
    {
      title: "5. Controlled Physical-Grammar Hypotheses (H0–H7)",
      body: diagnosis
        ? diagnosis.hypotheses
            .map(
              (h) =>
                `${h.code} (${h.error_class}): P=${(h.posterior_probability * 100).toFixed(1)}% [identifiable=${h.is_identifiable}]`,
            )
            .join(" | ")
        : "H0 nominal, H1 parameter, H2 Coulomb, H3 quadratic drag, H4 cubic stiffness, H5 actuator lag, H6 sensor, H7 unknown.",
    },
    {
      title: "6. Inference Methodology",
      body: "Multi-start bounded MLE followed by multi-chain MCMC with split R-hat / ESS convergence checks and Fisher identifiability.",
    },
    {
      title: "7. Recommended Discriminating Experiments",
      body: "Selected via CADI expected diagnostic decision-risk reduction normalized by experiment cost.",
    },
    {
      title: "8. New Experimental Results",
      body: "Sequential Bayesian belief update over acquired discriminating trajectories.",
    },
    {
      title: "9. Final Decision & Causal Separation",
      body: diagnosis
        ? `Causal Classification: ${
            diagnosis.causal_confidence === "experimentally_verified_cause"
              ? "EXPERIMENTALLY VERIFIED CAUSE"
              : diagnosis.causal_confidence === "unsupported_open_set"
                ? "UNSUPPORTED / OPEN-SET UNKNOWN"
                : "PLAUSIBLE EXPLANATION (passive fit; requires active discriminating verification)"
          }`
        : "Always separates experimentally verified cause from plausible explanation.",
    },
    {
      title: "10. Proposed Model Correction",
      body: "Explicit equation/parameter diff requiring human Reviewer/Admin/Owner approval; never auto-promoted.",
    },
    {
      title: "11. Held-Out & Unseen-Condition Validation",
      body: "Evaluated on independent episodes and unseen excitation regimes.",
    },
    {
      title: "12. Remaining Uncertainty & Domain Limitations",
      body: "Not certified for safety-critical control; real-world accuracy requires independent physical rig verification.",
    },
    {
      title: "13. Reproducibility & Provenance Manifest",
      body: diagnosis ? JSON.stringify(diagnosis.provenance) : "Explicit seed, solver tolerances, and library versions recorded per run.",
    },
  ];

  return (
    <div className="space-y-3">
      {sections.map((sec) => (
        <article
          key={sec.title}
          className="bg-[#0B1220] border border-slate-800 rounded p-4 space-y-1"
        >
          <h3 className="text-xs font-semibold uppercase tracking-wider text-[#38BDF8]">
            {sec.title}
          </h3>
          <p className="text-sm text-slate-200 font-mono break-words">{sec.body}</p>
        </article>
      ))}
    </div>
  );
}
