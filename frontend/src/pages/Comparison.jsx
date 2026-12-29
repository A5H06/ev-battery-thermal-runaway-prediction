// D. Model comparison: the Phase 7 results, read from the backend.

import { useState } from "react";
import { CartesianGrid, Line, LineChart, ReferenceLine, ResponsiveContainer, Scatter, ScatterChart, Tooltip, XAxis, YAxis } from "recharts";
import { getComparison } from "../api.js";
import { useRun } from "../RunContext.jsx";
import { compareModels, format, percent } from "../helpers.js";
import { Card, useBackend } from "../components/Basics.jsx";

const COLORS = { XGBoost: "var(--xgboost)", LSTM: "var(--lstm)", "Temperature alarm": "var(--measured)" };
const share = (v) => percent(v);
const plain = (v) => format(v, 2);
const seconds = (v) => `${format(v, 0)} s`;
const METRICS = [
  ["accuracy", "Accuracy", share], ["precision", "Precision", share], ["recall", "Recall", share], ["f1", "F1", plain],
  ["roc_auc", "ROC-AUC", plain], ["pr_auc", "PR-AUC", plain], ["false_alarm_rate", "False alarm rate (lower is better)", share],
  ["missed_events", "Missed ignitions", (v) => format(v, 0)], ["median_lead_time_s", "Typical warning time", seconds],
  ["separate_alarms_per_test", "Separate alarms per experiment", (v) => format(v, 1)],
];
const RANGE_METRICS = ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc", "false_alarm_rate"];
const COSTS = [
  ["median_prediction_ms", "Time for one prediction", (v) => `${format(v, 0)} ms`], ["memory_mb", "Memory while running", (v) => `${format(v, 0)} MB`],
  ["library_mb", "Library to install", (v) => `${format(v, 0)} MB`], ["final_training_s", "Training the final model", (v) => `${format(v, 1)} s`],
];

function Bars({ values }) {
  const longest = Math.max(...Object.values(values));
  return (
    <ul className="bars">
      {Object.entries(values).map(([model, v]) => (
        <li key={model}><span>{model}</span><span className="track"><i style={{ width: `${(v / longest) * 100}%`, background: COLORS[model] }} /></span>
          <strong>{percent(v)}</strong></li>
      ))}
    </ul>
  );
}

/** Dot and line per metric: the difference and its 95% range. A line that crosses 0 could be luck. */
function Differences({ rows }) {
  const most = Math.max(...rows.flatMap((r) => [Math.abs(r.low), Math.abs(r.high)])) * 1.1;
  const at = (v) => `${50 + (v / most) * 50}%`;
  return (
    <div className="ranges">
      <ul>
        {rows.map((r) => (
          <li key={r.metric}>
            <span>{METRICS.find(([key]) => key === r.metric)[1].replace(" (lower is better)", "")}</span>
            <span className="plot-row" tabIndex={0}
              title={`${format(r.value * 100)} points, 95% range ${format(r.low * 100)} to ${format(r.high * 100)}`}>
              <i className="zero" /><i className="range" style={{ left: at(r.low), right: `calc(100% - ${at(r.high)})` }} />
              <i className="dot-mark" style={{ left: at(r.value) }} />
            </span>
            <span className="number">{format(r.low * 100)} to {format(r.high * 100)}</span>
          </li>
        ))}
      </ul>
      <p className="muted small">Percentage points, LSTM minus XGBoost. The vertical line is 0. A range that crosses it could be luck.</p>
    </div>
  );
}

function NoiseChart({ rows }) {
  const levels = [...new Set(rows.map((r) => r.noise_c))];
  const data = levels.map((noise) => ({
    noise, ...Object.fromEntries(rows.filter((r) => r.noise_c === noise).map((r) => [r.model, r.false_alarm_rate * 100])),
  }));
  return (
    <>
      <ul className="legend">{["XGBoost", "LSTM"].map((m) => <li key={m}><i className="key" style={{ background: COLORS[m] }} />{m}</li>)}</ul>
      <div className="plot">
        <ResponsiveContainer width="100%" height="100%">
          <LineChart data={data} margin={{ top: 8, right: 12, bottom: 0, left: 0 }}>
            <CartesianGrid stroke="var(--grid)" vertical={false} />
            <XAxis dataKey="noise" type="number" domain={[0, 1]} ticks={[0, 0.25, 0.5, 0.75, 1]} stroke="var(--axis)" tick={{ fill: "var(--muted)" }}
              tickLine={false} tickFormatter={(v) => `${v} °C`} />
            <YAxis domain={[0, 25]} ticks={[0, 5, 10, 15, 20, 25]} width={48} axisLine={false} tickLine={false} tick={{ fill: "var(--muted)" }} tickFormatter={(v) => `${v}%`} />
            <Tooltip isAnimationActive={false} cursor={{ stroke: "var(--muted)" }} content={({ active, payload, label }) => active && payload?.length ? (
              <div className="tip"><p className="muted">{label} °C of noise</p>
                {payload.map((p) => <p key={p.dataKey}><i className="key" style={{ background: p.stroke }} /><strong>{format(p.value)}%</strong> {p.dataKey}</p>)}</div>
            ) : null} />
            {["XGBoost", "LSTM"].map((m) => (
              <Line key={m} dataKey={m} stroke={COLORS[m]} strokeWidth={2} dot={{ r: 4, fill: COLORS[m], stroke: "var(--card)", strokeWidth: 2 }} isAnimationActive={false} />
            ))}
          </LineChart>
        </ResponsiveContainer>
      </div>
    </>
  );
}

function WarningTimes({ tests }) {
  const most = Math.ceil(Math.max(...tests.flatMap((t) => [t.lead_time_xgb, t.lead_time_lstm])) / 100) * 100;
  const ticks = Array.from({ length: Math.floor(most / 200) + 1 }, (_, i) => i * 200);
  const axis = { type: "number", domain: [0, most], ticks, stroke: "var(--axis)", tick: { fill: "var(--muted)" }, tickLine: false };
  return (
    <div className="plot tall">
      <ResponsiveContainer width="100%" height="100%">
        <ScatterChart margin={{ top: 8, right: 12, bottom: 20, left: 12 }}>
          <CartesianGrid stroke="var(--grid)" />
          <XAxis {...axis} dataKey="lead_time_xgb" label={{ value: "XGBoost warning (s before ignition)", position: "insideBottom", offset: -12, fill: "var(--muted)" }} />
          <YAxis {...axis} dataKey="lead_time_lstm" width={48} label={{ value: "LSTM warning (s)", angle: -90, position: "insideLeft", fill: "var(--muted)", style: { textAnchor: "middle" } }} />
          <ReferenceLine segment={[{ x: 0, y: 0 }, { x: most, y: most }]} stroke="var(--muted)" strokeWidth={1.5} strokeDasharray="6 4" />
          <Tooltip isAnimationActive={false} cursor={false} content={({ active, payload }) => active && payload?.length ? (
            <div className="tip"><p className="muted">Experiment {payload[0].payload.experiment_id}</p>
              <p><i className="key" style={{ background: COLORS.XGBoost }} /><strong>{payload[0].payload.lead_time_xgb} s</strong> XGBoost</p>
              <p><i className="key" style={{ background: COLORS.LSTM }} /><strong>{payload[0].payload.lead_time_lstm} s</strong> LSTM</p></div>
          ) : null} />
          <Scatter data={tests} fill="var(--ink)" fillOpacity={0.6} stroke="var(--card)" strokeWidth={1} isAnimationActive={false} />
        </ScatterChart>
      </ResponsiveContainer>
    </div>
  );
}

function ThisRecording() {
  const { run, last } = useRun();
  const result = run && compareModels(run.answer, last);
  if (!result) return null;
  const first = (s) => (s == null ? "No alert" : `${s.toLocaleString("en")} s`);
  return (
    <Card title="On the recording you loaded" subtitle={run.title}>
      <dl className="inline">
        <div><dt>Seconds with the same alert</dt><dd>{percent(result.sameShare)}</dd></div>
        <div><dt>Average gap between the scores</dt><dd>{format(result.averageGap)} points</dd></div>
        <div><dt>First XGBoost alert</dt><dd>{first(result.firstAlert.xgboost)}</dd></div>
        <div><dt>First LSTM alert</dt><dd>{first(result.firstAlert.lstm)}</dd></div>
      </dl>
    </Card>
  );
}

export default function Comparison() {
  const { data, error } = useBackend(getComparison);
  const [part, setPart] = useState("all_75_in_rotation");
  if (!data) return <p className="muted" role="status">{error ?? "Loading the results…"}</p>;
  const scores = data.scores[part];
  if (!scores || !data.differences.length) {
    return <Card title="No results yet"><p>Run <code>python evaluation/compare.py</code> in the project folder, then reload this page.</p></Card>;
  }
  const gaps = data.differences.filter((d) => d.comparison === "LSTM minus XGBoost" && RANGE_METRICS.includes(d.metric));
  const real = gaps.filter((d) => !d.could_be_luck);
  const flicker = data.differences.find((d) => d.comparison === "LSTM minus XGBoost" && d.metric === "separate_alarms_per_test");
  const summary = [
    !real.length && "The gaps from accuracy to false alarm rate are small enough to be luck.",
    flicker && !flicker.could_be_luck && `One difference is real: the ${flicker.value < 0 ? "XGBoost" : "LSTM"} alarm switches on and off more often.`,
  ].filter(Boolean).join(" ");
  const ignited = data.per_experiment.filter((t) => t.ignited && t.lead_time_xgb != null && t.lead_time_lstm != null);
  const cleared = (model) => data.cooling_full_recordings.filter((r) => r.model === model);
  return (
    <>
      <ThisRecording />
      <Card title={real.length ? `${real.length} of ${gaps.length} differences between the models are larger than luck` : "The two models are equally accurate on this data"}
        subtitle={summary}
        action={
          <div className="switch" role="group" aria-label="Which experiments">
            {[["all_75_in_rotation", "All 75 experiments"], ["test_set", "Test set (15)"]].map(([key, label]) => (
              <button key={key} aria-pressed={part === key} onClick={() => setPart(key)}>{label}</button>
            ))}
          </div>
        }>
        <div className="table-scroll">
          <table>
            <thead><tr><th>Score</th>{Object.keys(COLORS).map((m) => <th key={m}><i className="key" style={{ background: COLORS[m] }} />{m}</th>)}</tr></thead>
            <tbody>
              {METRICS.map(([key, label, show]) => (
                <tr key={key}><td>{label}</td>{Object.keys(COLORS).map((m) => <td key={m}>{show(scores[m][key])}</td>)}</tr>
              ))}
            </tbody>
          </table>
        </div>
        {part === "all_75_in_rotation" && <p className="muted small">Each experiment was predicted by models that never saw it. Most of them helped choose the settings, so these scores are slightly optimistic.</p>}
      </Card>

      <div className="pair">
        <Card title="False alarms" subtitle="Share of readings without danger that still caused an alarm">
          <Bars values={Object.fromEntries(Object.keys(COLORS).map((m) => [m, scores[m].false_alarm_rate]))} />
        </Card>
        <Card title="How far apart are the models?" subtitle="95% range of each difference, all 75 experiments"><Differences rows={gaps} /></Card>
      </div>

      <div className="pair">
        {ignited.length > 0 && (
          <Card title="Which one warns first?" subtitle={`Each dot is one of ${ignited.length} ignitions. Below the dashed line, XGBoost warned first.`}>
            <WarningTimes tests={ignited} />
          </Card>
        )}
        {data.noise_test_simulated.length > 0 && (
          <Card title="False alarms with a noisy sensor" subtitle="Simulated noise, added to real recordings"><NoiseChart rows={data.noise_test_simulated} /></Card>
        )}
      </div>

      <div className="pair">
        {data.cooling_full_recordings.length > 0 && (
          <Card title="Cells that were saved" subtitle="Does the alarm clear while the cell cools down?">
            <div className="table-scroll"><table>
              <thead><tr><th>Alarm</th><th>Cleared</th><th>Cooling time in alarm</th></tr></thead>
              <tbody>{Object.keys(COLORS).map((m) => {
                const cells = cleared(m);
                return <tr key={m}><td>{m}</td><td>{cells.filter((c) => c.alarm_clears).length} of {cells.length}</td>
                  <td>{percent(cells.reduce((sum, c) => sum + c.share_of_cooling_in_alarm, 0) / cells.length)}</td></tr>;
              })}</tbody>
            </table></div>
          </Card>
        )}
        {data.speed.XGBoost && (
          <Card title="Computing power" subtitle="Measured on the project laptop, without a graphics card. The LSTM ran in PyTorch here. The app now needs PyTorch only for training.">
            <div className="table-scroll"><table>
              <thead><tr><th>Cost</th><th>XGBoost</th><th>LSTM</th></tr></thead>
              <tbody>{COSTS.map(([key, label, show]) => (
                <tr key={key}><td>{label}</td><td>{show(data.speed.XGBoost[key])}</td><td>{show(data.speed.LSTM[key])}</td></tr>
              ))}</tbody>
            </table></div>
          </Card>
        )}
      </div>
    </>
  );
}
