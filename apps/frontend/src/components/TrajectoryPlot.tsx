import { useEffect, useRef } from "react";
import Plotly from "plotly.js-dist-min";

interface TrajectoryPlotProps {
  title: string;
  time: number[];
  observed?: number[];
  simulated: number[];
  yUnit: string;
}

export function TrajectoryPlot({ title, time, observed, simulated, yUnit }: TrajectoryPlotProps) {
  const plotRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    const el = plotRef.current;
    if (!el || time.length === 0) return;

    const traces: Array<Record<string, unknown>> = [
      {
        x: time,
        y: simulated,
        name: "Simulated Model",
        type: "scatter",
        mode: "lines",
        line: { color: "#38BDF8", width: 2 },
      },
    ];
    if (observed && observed.length === time.length) {
      traces.push({
        x: time,
        y: observed,
        name: "Observed Reference",
        type: "scatter",
        mode: "lines",
        line: { color: "#0D9488", width: 2, dash: "dot" },
      });
    }

    void Plotly.newPlot(
      el,
      traces,
      {
        title: { text: title, font: { color: "#E2E8F0", size: 13 } },
        paper_bgcolor: "#111D30",
        plot_bgcolor: "#0B1220",
        font: { color: "#CBD5E1", size: 11 },
        margin: { l: 50, r: 20, t: 36, b: 40 },
        xaxis: { title: "Time (s)", gridcolor: "#1E293B" },
        yaxis: { title: `Response (${yUnit})`, gridcolor: "#1E293B" },
      },
      { responsive: true, displaylogo: false },
    );

    return () => {
      Plotly.purge(el);
    };
  }, [title, time, observed, simulated, yUnit]);

  return <div ref={plotRef} className="w-full h-[260px] rounded border border-slate-800" />;
}
