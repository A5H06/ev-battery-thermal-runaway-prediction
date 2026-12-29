// F. Data upload: check a CSV file, preview it, then run both models.

import { useRef, useState } from "react";
import { useNavigate } from "react-router-dom";
import { CircleCheck, FileUp, TriangleAlert } from "lucide-react";
import { checkCsv, getSample } from "../api.js";
import { useRun } from "../RunContext.jsx";
import { Card, Notes, SampleList } from "../components/Basics.jsx";

const COLUMNS = [
  ["temperature_c", "Surface temperature in °C", "Yes"], ["time_s", "Seconds, exactly 1 apart", "No"],
  ["voltage_v", "Voltage in V (shown, not used)", "No"], ["current_a", "Current in A (shown, not used)", "No"],
  ["internal_resistance_mohm", "Internal resistance in mΩ (shown, not used)", "No"],
];

async function downloadExample() {
  const { readings } = await getSample("simulated");
  const header = Object.keys(readings[0]);
  const text = [header.join(","), ...readings.map((r) => header.map((h) => r[h]).join(","))].join("\n");
  const link = document.createElement("a");
  link.href = URL.createObjectURL(new Blob([text], { type: "text/csv" }));
  link.download = "simulated_example.csv";
  link.click();
  URL.revokeObjectURL(link.href);
}

function Preview({ rows, columns }) {
  return (
    <div className="table-scroll">
      <table>
        <thead><tr><th>Row</th>{columns.map((c) => <th key={c}>{c}</th>)}</tr></thead>
        <tbody>{rows.map((r, i) => <tr key={i}><td>{i + 1}</td>{columns.map((c) => <td key={c}>{r[c] ?? "empty"}</td>)}</tr>)}</tbody>
      </table>
    </div>
  );
}

export default function DataUpload() {
  const { start, loading } = useRun();
  const navigate = useNavigate();
  const input = useRef(null);
  const [file, setFile] = useState(null);
  const [check, setCheck] = useState(null);
  const [problem, setProblem] = useState(null);
  const [busy, setBusy] = useState(false);
  const [battery, setBattery] = useState("");
  const [over, setOver] = useState(false);

  async function choose(chosen) {
    if (!chosen) return;
    setFile(chosen);
    setCheck(null);
    setProblem(null);
    setBusy(true);
    setBattery(chosen.name.replace(/\.[^.]*$/, "").slice(0, 50));
    try {
      setCheck(await checkCsv(chosen));
    } catch (e) {
      setProblem(e.message);
    } finally {
      setBusy(false);
    }
  }

  async function run() {
    const ok = await start(async () => ({
      battery_id: battery.trim() || "unnamed", source: "csv", readings: check.readings,
      title: battery.trim() || "unnamed", label: `UPLOADED FILE: ${file.name}, not live data`,
    }));
    if (ok) navigate("/");
  }

  return (
    <>
      <Card title="Upload a CSV file" subtitle="Temperature once per second, at least 45 rows. The file is checked on this computer."
        action={<button className="quiet" onClick={() => downloadExample().catch((e) => setProblem(e.message))}>Download an example</button>}>
        <div className={`drop ${over ? "over" : ""}`}
          onDragOver={(e) => { e.preventDefault(); setOver(true); }} onDragLeave={() => setOver(false)}
          onDrop={(e) => { e.preventDefault(); setOver(false); choose(e.dataTransfer.files[0]); }}>
          <FileUp aria-hidden="true" />
          <p>{busy ? "Checking the file…" : "Drop a file here, or"}</p>
          <button className="primary" disabled={busy} onClick={() => input.current.click()}>Choose a file</button>
          <input ref={input} type="file" accept=".csv,text/csv" hidden aria-label="CSV file"
            onChange={(e) => { choose(e.target.files[0]); e.target.value = ""; }} />
        </div>

        {problem && <div className="notice error" role="alert"><TriangleAlert aria-hidden="true" /><p>{problem}</p></div>}
        {check && !check.valid && (
          <div className="notice error" role="alert">
            <TriangleAlert aria-hidden="true" />
            <div><strong>{file.name} cannot be used yet</strong><ul>{check.problems.map((p) => <li key={p}>{p}</li>)}</ul></div>
          </div>
        )}
        {check?.valid && (
          <div className="notice good" role="status">
            <CircleCheck aria-hidden="true" /><p><strong>{file.name} is ready.</strong> {check.row_count.toLocaleString("en")} rows, one per second.</p>
          </div>
        )}
        <Notes items={check?.notes} />
        {check?.valid && (
          <form className="run-form" onSubmit={(e) => { e.preventDefault(); run(); }}>
            <label>Battery name<input value={battery} maxLength={50} onChange={(e) => setBattery(e.target.value)} /></label>
            <button className="primary" disabled={loading}>{loading ? "Running both models…" : "Run prediction"}</button>
          </form>
        )}
        {check?.preview.length > 0 && <><h3>First {check.preview.length} rows</h3><Preview rows={check.preview} columns={check.columns_found} /></>}
      </Card>

      <Card title="Or use a sample" subtitle="Click one to run both models and open the result.">
        <SampleList onLoaded={() => navigate("/")} />
      </Card>

      <Card title="Columns">
        <div className="table-scroll"><table>
          <thead><tr><th>Column</th><th>Meaning</th><th>Required</th></tr></thead>
          <tbody>{COLUMNS.map(([name, meaning, required]) => <tr key={name}><td><code>{name}</code></td><td>{meaning}</td><td>{required}</td></tr>)}</tbody>
        </table></div>
      </Card>
    </>
  );
}
