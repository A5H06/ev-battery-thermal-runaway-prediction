// Risk score of both models over time, with their warning levels.

import { MODELS, format } from "../helpers.js";
import TimeChart from "./TimeChart.jsx";

const TICKS = [0, 20, 40, 60, 80, 100];

export default function RiskChart({ info, answer, rows, until, last }) {
  const names = Object.keys(answer.series.models);
  const levels = names
    .filter((n) => info?.models[n].warning_level != null)
    .map((n) => ({ value: info.models[n].warning_level, label: `${MODELS[n].title} warning level ${format(info.models[n].warning_level)}` }))
    .sort((a, b) => a.value - b.value)
    .map((level, i, all) => ({ ...level, below: i === 0 && all.length > 1 }));
  return (
    <TimeChart title="Risk score" subtitle="Estimated chance of ignition within 3 minutes, from 0 to 100"
      rows={rows} until={until} last={last} ticks={TICKS} levels={levels}
      lines={names.map((n) => ({ key: n, name: MODELS[n].title, color: MODELS[n].color }))} />
  );
}
