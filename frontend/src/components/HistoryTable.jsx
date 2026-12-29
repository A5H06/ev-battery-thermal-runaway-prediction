// Saved predictions, newest first. Used by the alert centre and the history page.

import { useState } from "react";
import { getHistory } from "../api.js";
import { useRun } from "../RunContext.jsx";
import { MODELS, SOURCES, format } from "../helpers.js";
import { AlertBadge, Card, useBackend } from "./Basics.jsx";

const PAGE_SIZE = 20;

function ModelCell({ alert, risk }) {
  return alert ? <td>{format(risk)} <span className="muted">{alert}</span></td> : <td className="muted">Not used</td>;
}

export default function HistoryTable({ title, alertsOnly = false }) {
  const { run } = useRun();
  const [alert, setAlert] = useState("");
  const [source, setSource] = useState("");
  const [page, setPage] = useState(0);
  const filters = { limit: PAGE_SIZE, offset: page * PAGE_SIZE, alert, source, alerts_only: alertsOnly };
  const { data, error, reload } = useBackend(() => getHistory(filters), [alert, source, page, alertsOnly, run?.answer]);
  const pages = Math.max(1, Math.ceil((data?.total ?? 0) / PAGE_SIZE));
  const change = (set) => (e) => { set(e.target.value); setPage(0); };

  return (
    <Card title={title} subtitle="Each row shows the result at the end of a recording."
      action={<button className="quiet" onClick={reload}>Refresh</button>}>
      <div className="filters">
        <label>Alert
          <select value={alert} onChange={change(setAlert)}>
            <option value="">All</option>
            {!alertsOnly && <option>Safe</option>}
            <option>Warning</option><option>Critical</option>
          </select>
        </label>
        <label>Source
          <select value={source} onChange={change(setSource)}>
            <option value="">All</option>
            {Object.entries(SOURCES).map(([key, name]) => <option key={key} value={key}>{name}</option>)}
          </select>
        </label>
      </div>
      {error && <p role="alert">{error}</p>}
      {data?.total === 0 && <p className="muted">{alert || source ? "Nothing matches these filters." : alertsOnly ? "No alerts have been saved yet." : "No predictions have been saved yet. Load a sample or upload a file."}</p>}
      {data?.total > 0 && (
        <>
          <div className="table-scroll">
            <table>
              <thead><tr><th>Time</th><th>Battery</th><th>Source</th><th>Alert</th><th>Temperature</th><th>{MODELS.xgboost.title}</th><th>{MODELS.lstm.title}</th></tr></thead>
              <tbody>
                {data.items.map((item) => (
                  <tr key={item.id}>
                    <td>{new Date(item.created_at).toLocaleString()}</td>
                    <td className="name">{item.battery_id}</td>
                    <td>{SOURCES[item.source] ?? item.source}</td>
                    <td><AlertBadge level={item.overall_alert} /></td>
                    <td>{format(item.latest_temperature_c)} °C</td>
                    <ModelCell alert={item.xgboost_alert} risk={item.xgboost_risk_score} />
                    <ModelCell alert={item.lstm_alert} risk={item.lstm_risk_score} />
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <div className="pager">
            <button className="quiet" disabled={page === 0} onClick={() => setPage(page - 1)}>Newer</button>
            <span className="muted">Page {page + 1} of {pages}, {data.total.toLocaleString("en")} in total</span>
            <button className="quiet" disabled={page + 1 >= pages} onClick={() => setPage(page + 1)}>Older</button>
          </div>
        </>
      )}
    </Card>
  );
}
