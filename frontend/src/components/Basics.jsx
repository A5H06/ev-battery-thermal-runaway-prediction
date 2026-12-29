// Small building blocks used on several pages.

import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { CircleCheck, Info, LoaderCircle, OctagonAlert, TriangleAlert, X } from "lucide-react";
import { getSamples } from "../api.js";
import { useRun } from "../RunContext.jsx";
import { format } from "../helpers.js";

export const ALERT_ICONS = { Safe: CircleCheck, Warning: TriangleAlert, Critical: OctagonAlert };

/** Always an icon and a word, so the meaning never depends on colour alone. */
export function AlertBadge({ level, large = false }) {
  const Icon = ALERT_ICONS[level] ?? LoaderCircle;
  return (
    <span className={`badge ${(level ?? "none").toLowerCase()} ${large ? "large" : ""}`}>
      <Icon aria-hidden="true" />
      {level ?? "Collecting data"}
    </span>
  );
}

export function Card({ title, subtitle, action, className = "", children }) {
  return (
    <section className={`card ${className}`}>
      {(title || action) && (
        <header>
          <div>
            {title && <h2>{title}</h2>}
            {subtitle && <p className="muted">{subtitle}</p>}
          </div>
          {action}
        </header>
      )}
      {children}
    </section>
  );
}

export function ErrorNotice({ title, children, onClose }) {
  return (
    <div className="notice error" role="alert">
      <TriangleAlert aria-hidden="true" />
      <div><strong>{title}</strong><p>{children}</p></div>
      {onClose && <button className="icon-button" onClick={onClose} aria-label="Close this message"><X /></button>}
    </div>
  );
}

export function Notes({ items }) {
  if (!items?.length) return null;
  return (
    <div className="notice">
      <Info aria-hidden="true" />
      <ul>{items.map((text) => <li key={text}>{text}</li>)}</ul>
    </div>
  );
}

export function Tile({ label, value, digits = 1, unit, missing = "Not measured" }) {
  return (
    <div className="tile">
      <span className="muted">{label}</span>
      {value == null ? <span className="not-measured">{missing}</span>
        : <span className="value">{typeof value === "number" ? format(value, digits) : value} <small>{unit}</small></span>}
    </div>
  );
}

/** Loads something from the backend once, and again after `reload()` or when the backend returns. */
export function useBackend(load, dependencies = []) {
  const { health } = useRun();
  const [state, setState] = useState({ data: null, error: null });
  const [count, setCount] = useState(0);
  const online = health.state === "online";
  useEffect(() => {
    let current = true;
    load()
      .then((data) => current && setState({ data, error: null }))
      .catch((error) => current && setState((old) => ({ ...old, error: error.message })));
    return () => { current = false; };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [...dependencies, count, online]);
  return { ...state, reload: () => setCount((c) => c + 1) };
}

/** `onLoaded` runs once the models have answered, for a page that does not show the result itself. */
export function SampleList({ onLoaded }) {
  const { loadSample, loading, run } = useRun();
  const { data } = useBackend(getSamples);
  return (
    <div className="samples">
      {(data ?? []).map((s) => (
        <button key={s.id} className="sample" disabled={loading} onClick={async () => { if (await loadSample(s.id)) onLoaded?.(); }}
          aria-pressed={run?.battery_id === s.id && run?.source === s.source}>
          <span className="tag">{s.source === "simulated" ? "Simulated" : "Lab recording"}</span>
          <strong>{s.title}</strong>
          <span className="muted">{s.description}</span>
        </button>
      ))}
    </div>
  );
}

/** Shown instead of a page when no recording is loaded yet. */
export function NoRecording() {
  const { loading } = useRun();
  return (
    <Card title="Choose a recording" subtitle="Nothing is connected to a vehicle, so start with a sample or your own file.">
      {loading && <p className="muted" role="status">Running both models…</p>}
      <SampleList />
      <p><Link to="/upload">Upload a CSV file instead</Link></p>
    </Card>
  );
}
