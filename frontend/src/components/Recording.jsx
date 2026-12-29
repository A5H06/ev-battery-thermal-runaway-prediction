// What is on screen (the source label) and which second of it (the replay bar).

import { Link } from "react-router-dom";
import { Pause, Play, SkipForward, Tag } from "lucide-react";
import { useRun } from "../RunContext.jsx";

export function SourceBanner() {
  const { run, loading } = useRun();
  return (
    <div className="source" data-kind={run.source}>
      <Tag aria-hidden="true" />
      <p><strong>{run.label}</strong><span>{run.title}</span></p>
      <Link to="/upload">{loading ? "Loading…" : "Change"}</Link>
    </div>
  );
}

export function ReplayBar() {
  const { second, last, playing, speed, togglePlay, seek, setSpeed } = useRun();
  const atEnd = second === last;
  return (
    <div className="replay">
      <button className="primary" onClick={togglePlay}>
        {playing ? <Pause aria-hidden="true" /> : <Play aria-hidden="true" />}
        {playing ? "Pause" : "Replay"}
      </button>
      <input type="range" min={0} max={last} value={second} onChange={(e) => seek(Number(e.target.value))}
        aria-label="Second of the recording" style={{ "--done": `${(second / last) * 100}%` }} />
      <output>{second.toLocaleString("en")} s of {last.toLocaleString("en")} s</output>
      <label>
        <span>Speed</span>
        <select value={speed} onChange={(e) => setSpeed(Number(e.target.value))}>
          {[10, 30, 60, 120].map((s) => <option key={s} value={s}>{s}×</option>)}
        </select>
      </label>
      <button className="icon-button to-end" onClick={() => seek(last)} disabled={atEnd} aria-label="Go to the end"><SkipForward /></button>
    </div>
  );
}
