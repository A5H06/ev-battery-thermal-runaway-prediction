// A. Main dashboard: the state of the battery at one second.

import { getModelInfo } from "../api.js";
import { useRun } from "../RunContext.jsx";
import { MODELS, format, percent } from "../helpers.js";
import { AlertBadge, NoRecording, Notes, Tile, useBackend } from "../components/Basics.jsx";
import RiskGauge from "../components/RiskGauge.jsx";
import RiskChart from "../components/RiskChart.jsx";
import TimeChart from "../components/TimeChart.jsx";

export default function Dashboard() {
  const { run, rows, now, second, last, playing, detail, detailIsCurrent } = useRun();
  const { data: info } = useBackend(getModelInfo);
  if (!run) return <NoRecording />;

  const { overall } = now;
  const levels = info?.models[overall.model];
  const monitoring = playing ? "Replaying" : second === last ? "Recording ended" : "Paused";
  return (
    <>
      <div className="cluster">
        <div className="tiles">
          <Tile label="Monitoring status" value={monitoring} />
          <Tile label="Surface temperature" value={now.temperature} unit="°C" />
          <Tile label="Heating rate over 30 s" value={now.heatingRate} digits={2} unit="°C per second" />
        </div>
        <section className="card dial" aria-label="Overall risk">
          <RiskGauge risk={overall.risk} alert={overall.alert} message={overall.message}
            model={MODELS[overall.model].title} warningLevel={levels?.warning_level} />
          <dl className="small">
            <div><dt>Ignition within 3 minutes</dt><dd>{overall.risk == null ? "–" : `${format(overall.risk)}%`}<span className="muted"> Warning from {format(levels?.warning_level)}%</span></dd></div>
            <div><dt>Ignition within 1 minute</dt><dd>{percent(overall.oneMinute, 1)}<span className="muted"> Critical from {percent(levels?.critical_level_60s_probability, 1)}</span></dd></div>
          </dl>
        </section>
        <div className="tiles">
          <Tile label="Voltage" value={now.voltage} digits={2} unit="V" />
          <Tile label="Current" value={now.current} unit="A" />
          <Tile label="Internal resistance" value={now.resistance} unit="mΩ" />
        </div>
      </div>

      <div className="pair">
        {Object.entries(run.answer.models).map(([name, model]) => (
          <div className="card opinion" key={name}>
            <i className="key" style={{ background: MODELS[name].color }} />
            <strong>{MODELS[name].title}</strong>
            {model.available
              ? <><AlertBadge level={now.models[name].alert} /><span className="value">{format(now.models[name].risk)}</span></>
              : <span className="muted">Unavailable. {model.problem}</span>}
          </div>
        ))}
      </div>
      {detailIsCurrent && <Notes items={detail.notes} />}

      <div className="pair">
        <RiskChart info={info} answer={run.answer} rows={rows} until={second} last={last} />
        <TimeChart title="Surface temperature" rows={rows} until={second} last={last} unit="°C"
          lines={[{ key: "temperature", name: "Temperature", color: "var(--measured)" }]} />
      </div>
    </>
  );
}
