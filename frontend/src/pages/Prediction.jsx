// C. AI prediction: what each model says at one second, and why.

import { getModelInfo } from "../api.js";
import { useRun } from "../RunContext.jsx";
import { MODELS, calibrationFor, format, percent } from "../helpers.js";
import { AlertBadge, Card, NoRecording, Notes, useBackend } from "../components/Basics.jsx";
import RiskChart from "../components/RiskChart.jsx";

const UNITS = { surface_temp_c: "°C", dT_dt_10s: "°C/s", dT_dt_30s: "°C/s", dT_dt_change_30s: "°C/s" };

function ModelCard({ name, result, now, info }) {
  const title = <><i className="key" style={{ background: MODELS[name].color }} />{MODELS[name].title}</>;
  if (!result.available) {
    return <Card title={title}><p>Unavailable. {result.problem}</p></Card>;
  }
  const band = calibrationFor(info?.calibration ?? [], now.risk);
  return (
    <Card title={title} action={<AlertBadge level={now.alert} />}>
      <p className="big">{format(now.risk)}<small> risk score out of 100</small></p>
      <div className="meter" aria-hidden="true">
        <span style={{ width: `${now.risk ?? 0}%`, background: MODELS[name].color }} />
        {info?.warning_level != null && <i style={{ left: `${info.warning_level}%` }} />}
      </div>
      <h3>What the model estimates</h3>
      <dl>
        <div><dt>Ignition within 3 minutes</dt><dd>{percent(result.probability_180s, 1)}<span className="muted"> Warning from {format(info?.warning_level)}%</span></dd></div>
        <div><dt>Ignition within 1 minute</dt><dd>{percent(result.probability_60s, 1)}<span className="muted"> Critical from {percent(info?.critical_level_60s_probability, 1)}</span></dd></div>
        <div><dt>Within the range it was trained on</dt><dd>{result.inside_tested_range ? "Yes" : "No"}</dd></div>
      </dl>
      <p className="muted small">The alarm levels are low on purpose: missing an ignition is worse than a false alarm. Each prediction has its own level,
        so an alert can be Critical while the risk score still looks low.</p>
      <h3>How often that came true in the lab</h3>
      {band ? (
        <p>When {MODELS[name].title} scored {band.from_score} to {band.to_score}, ignition followed within 3 minutes
          in <strong>{format(band.ignition_followed_percent)}%</strong> of {band.readings.toLocaleString("en")} lab readings.</p>
      ) : <p className="muted">Not available.</p>}
    </Card>
  );
}

function Reasons({ contributions }) {
  const longest = Math.max(...contributions.map((c) => Math.abs(c.effect)), 0.001);
  return (
    <>
      <ul className="legend">
        <li><i className="block raises" />Raises the risk</li>
        <li><i className="block lowers" />Lowers the risk</li>
      </ul>
      <ul className="reasons">
        {contributions.map((c) => {
          const up = c.effect > 0;
          return (
            <li key={c.feature}>
              <span>{c.name}<small className="muted">{format(c.value, c.feature === "surface_temp_c" ? 1 : 2)} {UNITS[c.feature]}</small></span>
              <span className="bar"><i className={up ? "raises" : "lowers"} style={{ width: `${(Math.abs(c.effect) / longest) * 50}%` }} /></span>
              <span className="number">{up ? "+" : "−"}{format(Math.abs(c.effect), 2)}</span>
            </li>
          );
        })}
      </ul>
    </>
  );
}

function CalibrationTable({ info }) {
  const names = Object.keys(MODELS);
  return (
    <div className="table-scroll">
      <table>
        <thead><tr><th>Risk score</th>{names.map((n) => <th key={n}>{MODELS[n].title}: ignition followed</th>)}</tr></thead>
        <tbody>
          {info.models.xgboost.calibration.map((band, i) => (
            <tr key={band.from_score}>
              <td>{band.from_score} to {band.to_score}</td>
              {names.map((n) => <td key={n}>{format(info.models[n].calibration[i]?.ignition_followed_percent)}%</td>)}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export default function Prediction() {
  const { run, rows, now, second, last, playing, detail, detailIsCurrent } = useRun();
  const { data: info } = useBackend(getModelInfo);
  if (!run) return <NoRecording />;
  if (!detail) {
    return <Card title="Collecting data"><p>The models need 45 readings before they can give a confirmed answer. Move the slider further right.</p></Card>;
  }
  const reasons = detail.models.xgboost?.contributions ?? [];
  return (
    <div className={detailIsCurrent ? "stack" : "stack stale"} aria-busy={!detailIsCurrent}>
      <p className="muted lead">
        {playing ? "Pause the replay to update the explanation." : `What the models say at second ${second.toLocaleString("en")}, using only the readings up to then.`}
      </p>
      <div className="pair">
        {Object.entries(detail.models).map(([name, result]) => (
          <ModelCard key={name} name={name} result={result} info={info?.models[name]}
            now={detailIsCurrent || !now.models[name] ? { risk: result.risk_score, alert: result.alert } : now.models[name]} />
        ))}
      </div>
      <Notes items={detail.notes} />

      <Card title="Why XGBoost gave this score" subtitle="SHAP values: how far each input pushed the score up or down at this second">
        {reasons.length ? <Reasons contributions={reasons} /> : <p>XGBoost is unavailable, so there is no explanation.</p>}
        <p className="muted small">The numbers are pushes on the model's internal scale (log-odds), not percentages. SHAP explains the model, not the
          chemistry of the battery. The LSTM has no such breakdown.</p>
      </Card>

      <RiskChart info={info} answer={run.answer} rows={rows} until={second} last={last} />

      {info && info.models.xgboost.calibration.length > 0 && (
        <Card title="Can the scores be trusted?" subtitle="How often ignition really followed within 3 minutes, for lab readings each model had never seen">
          <CalibrationTable info={info} />
          <p className="muted small">This held in heated single-cell lab tests. It has not been checked for battery packs or cars.</p>
        </Card>
      )}
    </div>
  );
}
