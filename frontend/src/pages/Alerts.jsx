// E. Alert centre: alerts in this recording, and earlier ones.

import { useRun } from "../RunContext.jsx";
import { CLEAR_AFTER_S, FIRST_PREDICTION, MODELS, alertBlocks, explain, secondTicks } from "../helpers.js";
import { AlertBadge, Card, NoRecording } from "../components/Basics.jsx";
import HistoryTable from "../components/HistoryTable.jsx";

function Timeline({ models, second, last }) {
  const width = (seconds) => `${(seconds / (last + 1)) * 100}%`;
  return (
    <div className="timeline">
      {models.map(([name, model]) => (
        <div className="lane" key={name}>
          <span>{MODELS[name].title}</span>
          <div className="strip">
            {alertBlocks(model.alert_changes, second).map((b) => (
              <i key={b.from} className={b.level.toLowerCase()} style={{ left: width(b.from), width: `calc(${width(b.to - b.from)} - 2px)` }}
                title={`${b.level}: ${b.from} s to ${b.to} s`} />
            ))}
          </div>
        </div>
      ))}
      <div className="lane scale" aria-hidden="true">
        <span />
        <div className="strip">{secondTicks(last).map((s) => <small key={s} style={{ left: width(s) }}>{s} s</small>)}</div>
      </div>
      <ul className="legend">{["Safe", "Warning", "Critical"].map((l) => <li key={l}><AlertBadge level={l} /></li>)}</ul>
    </div>
  );
}

function Events({ models, second }) {
  const events = models
    .flatMap(([name, model]) => model.alert_changes.slice(1).map((change, i) => ({ ...change, name, before: model.alert_changes[i].level })))
    .filter((e) => e.second <= second)
    .sort((a, b) => b.second - a.second);
  if (!events.length) return <p className="muted">No alert has been raised up to this second.</p>;
  return (
    <div className="table-scroll">
      <table>
        <thead><tr><th>Second</th><th>Model</th><th>Before</th><th>After</th></tr></thead>
        <tbody>
          {events.map((e) => (
            <tr key={`${e.name}-${e.second}`}><td>{e.second.toLocaleString("en")} s</td><td>{MODELS[e.name].title}</td><td>{e.before}</td><td><AlertBadge level={e.level} /></td></tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export default function Alerts() {
  const { run, now, second, last } = useRun();
  const models = run ? Object.entries(run.answer.models).filter(([, m]) => m.available) : [];
  return (
    <>
      {!run ? <NoRecording /> : (
        <>
          <div className="pair">
            {models.map(([name]) => {
              const { alert, status } = now.models[name];
              return (
                <Card key={name} title={MODELS[name].title} action={<AlertBadge level={alert} large />}>
                  <p>{explain(status, alert)}</p>
                </Card>
              );
            })}
          </div>
          <Card title="Alerts in this recording"
            subtitle={`The first ${FIRST_PREDICTION} s have no prediction. An alert clears after ${CLEAR_AFTER_S} s of lower risk.`}>
            <Timeline models={models} second={second} last={last} />
            <Events models={models} second={second} />
          </Card>
        </>
      )}
      <HistoryTable title="Earlier alerts" alertsOnly />
    </>
  );
}
