// The large dial: the alert as a word, and a ring that shows the risk score from 0 to 100.

import { CircleOff, LoaderCircle } from "lucide-react";
import { format } from "../helpers.js";
import { ALERT_ICONS } from "./Basics.jsx";

const SIZE = 300, CENTER = SIZE / 2, RADIUS = 122, ICON = 42;
const START = 150, SWEEP = 240; // degrees, clockwise, with the gap at the bottom

function point(score, radius) {
  const angle = ((START + (score / 100) * SWEEP) * Math.PI) / 180;
  return [CENTER + radius * Math.cos(angle), CENTER + radius * Math.sin(angle)];
}

function arc(from, to) {
  const [x1, y1] = point(from, RADIUS);
  const [x2, y2] = point(to, RADIUS);
  return `M ${x1} ${y1} A ${RADIUS} ${RADIUS} 0 ${((to - from) / 100) * SWEEP > 180 ? 1 : 0} 1 ${x2} ${y2}`;
}

/** Without an `alert`, the dial shows no score. `unknown` says why, if it is not because data is still being collected. */
export default function RiskGauge({ risk, alert, message, warningLevel, model, unknown }) {
  const Icon = ALERT_ICONS[alert] ?? (unknown ? CircleOff : LoaderCircle);
  const word = alert ?? unknown ?? "Collecting data";
  const [[x1, y1], [x2, y2]] = [point(warningLevel ?? 0, RADIUS - 11), point(warningLevel ?? 0, RADIUS + 13)];
  return (
    <>
      <svg className={`gauge ${(alert ?? "none").toLowerCase()}`} viewBox={`0 0 ${SIZE} 226`} aria-hidden="true">
        <path className="track" d={arc(0, 100)} />
        {alert && risk > 0.5 && <path className="fill" d={arc(0, risk)} />}
        {[0, 20, 40, 60, 80, 100].map((score) => {
          const [x, y] = point(score, RADIUS - 24);
          return <text key={score} x={x} y={y + 4}>{score}</text>;
        })}
        {warningLevel != null && <line className="level" x1={x1} y1={y1} x2={x2} y2={y2} />}
        <Icon size={ICON} x={CENTER - ICON / 2} y={CENTER - 88} />
        <text className={alert ? "word" : "word long"} x={CENTER} y={CENTER + 10}>{word}</text>
      </svg>
      <span className="sr-only" aria-live="polite">{word}</span>
      <p>{message}</p>
      {alert && <p className="muted">Risk score <strong>{format(risk)}</strong> out of 100, from {model}</p>}
    </>
  );
}
