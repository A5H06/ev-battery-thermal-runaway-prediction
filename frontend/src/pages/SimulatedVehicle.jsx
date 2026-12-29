// H. Simulated vehicle: how live data from a car would look. Every value on this page is invented.

import { useEffect, useMemo, useState } from "react";
import { Bluetooth, CircleOff, Flame, Info, Snowflake, Tag, Unplug } from "lucide-react";
import { connectVehicle, controlVehicle, disconnectVehicle, getModelInfo, getVehicle } from "../api.js";
import { useRun } from "../RunContext.jsx";
import { MODELS, chartRows, firstWarnings, format, stateAt } from "../helpers.js";
import { AlertBadge, Card, ErrorNotice, Notes, Tile, useBackend } from "../components/Basics.jsx";
import RiskGauge from "../components/RiskGauge.jsx";
import RiskChart from "../components/RiskChart.jsx";
import TimeChart from "../components/TimeChart.jsx";

const ASK_EVERY_MS = 1000;
const RETRY_MS = 3000;
const SPEEDS = [1, 10, 30];
const SENSORS = [
  { id: "extra", title: "Extra battery sensor", text: "Made up. Reads above 127 °C, so the models can react." },
  { id: "car", title: "The car's own sensor", text: "Like a Kona or Niro. Whole degrees, and never above 127 °C." },
];

/** Asks the backend for the newest state once per second while the simulated car runs. */
function useVehicle() {
  const [car, setCar] = useState(null);
  const [error, setError] = useState(null);
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    if (busy) return undefined;
    let current = true, timer;
    const ask = () =>
      getVehicle()
        .then((state) => {
          if (!current) return;
          setCar(state);
          setError(null);
          if (state.state === "running") timer = setTimeout(ask, ASK_EVERY_MS);
        })
        .catch((e) => {
          if (!current) return;
          setError(e.message);
          timer = setTimeout(ask, RETRY_MS);
        });
    ask();
    return () => { current = false; clearTimeout(timer); };
  }, [busy]);

  const send = async (request) => {
    setBusy(true); // no questions in between, so an older answer cannot replace a newer one
    try {
      setCar(await request);
    } catch (e) {
      setError(e.message);
    } finally {
      setBusy(false);
    }
  };
  return { car, error, busy, send };
}

function SpeedSelect({ value, onChange, disabled }) {
  return (
    <label>
      <span>Speed</span>
      <select value={value} disabled={disabled} onChange={(e) => onChange(Number(e.target.value))}>
        {SPEEDS.map((s) => <option key={s} value={s}>{s}×</option>)}
      </select>
    </label>
  );
}

function Connect({ again, busy, onConnect }) {
  const [sensor, setSensor] = useState("extra");
  const [speed, setSpeed] = useState(10);
  return (
    <Card title={again ? "Start a new simulated drive" : "Connect to the simulated car"}
      subtitle={again ? "This replaces the recording below." : "A program plays the car and its Bluetooth adapter. No car or adapter is needed."}>
      <div className="samples">
        {SENSORS.map((s) => (
          <button key={s.id} className="sample" aria-pressed={sensor === s.id} onClick={() => setSensor(s.id)}>
            <span className="tag">Temperature from</span>
            <strong>{s.title}</strong>
            <span className="muted">{s.text}</span>
          </button>
        ))}
      </div>
      <div className="vehicle-controls">
        <button className="primary" disabled={busy} onClick={() => onConnect(sensor, speed)}>
          <Bluetooth aria-hidden="true" />Connect to simulated car
        </button>
        <SpeedSelect value={speed} onChange={setSpeed} />
      </div>
    </Card>
  );
}

function Controls({ car, busy, send }) {
  return (
    <div className="replay">
      <button className="primary heat" disabled={busy} onClick={() => send(controlVehicle({ heating: !car.heating }))}>
        {car.heating ? <Snowflake aria-hidden="true" /> : <Flame aria-hidden="true" />}
        {car.heating ? "Stop the heating" : "Overheat the simulated battery"}
      </button>
      <output>{car.reading_count.toLocaleString("en")} s driven</output>
      <SpeedSelect value={car.speed} disabled={busy} onChange={(speed) => send(controlVehicle({ speed }))} />
      <button className="quiet" disabled={busy} onClick={() => send(disconnectVehicle())}><Unplug aria-hidden="true" />Disconnect</button>
    </div>
  );
}

function Ended({ car }) {
  const warnings = car.answer ? firstWarnings(car.answer) : [];
  return (
    <div className="notice" role="status">
      <Info aria-hidden="true" />
      <div>
        <strong>{car.reason}</strong>
        {warnings.length > 0 && (
          <p>
            {warnings.map((w) => `${MODELS[w.name].title}: ${w.before == null ? "no warning" : `first warning ${w.before} s before the end`}`).join(". ")}.
            {" "}The values are invented, so this says nothing about how good the models are.
          </p>
        )}
      </div>
    </div>
  );
}

function AdapterMessages({ car }) {
  const { latest } = car;
  const decoded = [
    ["Highest battery temperature", latest.temperature_c, 1, "°C"],
    ["Lowest battery temperature", latest.lowest_temperature_c, 0, "°C"],
    ["Voltage", latest.voltage_v, 1, "V"],
    ["Current", latest.current_a, 1, "A"],
    ["Highest cell voltage", latest.highest_cell_v, 2, "V"],
    ["Lowest cell voltage", latest.lowest_cell_v, 2, "V"],
  ];
  return (
    <Card title="Messages from the adapter" subtitle="What the backend asked in the last second, the simulated answer, and what it means.">
      <div className="pair">
        <div>
          {car.exchange.map((e) => (
            <div className="exchange" key={e.sent}>
              <p>Sent <code>{e.sent}</code>{e.sent === "22FE01" && <span className="muted"> (made-up request for the extra sensor)</span>}</p>
              <pre tabIndex={0}>{e.received}</pre>
            </div>
          ))}
        </div>
        <dl>{decoded.map(([name, value, digits, unit]) => <div key={name}><dt>{name}</dt><dd>{format(value, digits)} {unit}</dd></div>)}</dl>
      </div>
    </Card>
  );
}

/** A sensor at its limit hides the danger, so "Safe" must not be shown. */
function LiveBadge({ level, blind }) {
  if (!blind) return <AlertBadge level={level} />;
  return <span className="badge"><CircleOff aria-hidden="true" />Risk unknown</span>;
}

function LiveView({ car, info }) {
  const { answer, latest } = car;
  const last = car.reading_count - 1;
  const rows = useMemo(() => (answer ? chartRows(answer) : []), [answer]);
  const now = useMemo(() => (answer ? stateAt(answer, last) : null), [answer, last]);
  const main = now?.overall.model ?? "xgboost";
  const levels = info?.models[main];
  const notes = [car.sensor_note, ...(answer?.notes ?? []), car.problem].filter(Boolean);
  const isBlind = (alert) => car.sensor_at_limit && alert === "Safe";
  const blind = isBlind(now?.overall.alert);
  let message = now?.overall.message ?? car.problem;
  if (blind) message = "The sensor is at its highest value. The battery may be much hotter, so the models cannot judge the risk.";
  message ??= `Reading ${car.reading_count} of the ${car.readings_needed} the models need to start.`;
  return (
    <>
      <div className="cluster">
        <div className="tiles">
          <Tile label="Simulated car" value={car.state === "running" ? "Connected" : "Disconnected"} />
          <Tile label="Highest battery temperature" value={latest.temperature_c} unit="°C" />
          <Tile label="Heating rate over 30 s" value={now?.heatingRate} digits={2} unit="°C per second" missing="Collecting data" />
        </div>
        <section className="card dial" aria-label="Overall risk">
          <RiskGauge risk={now?.overall.risk} alert={blind ? null : now?.overall.alert} unknown={blind ? "Risk unknown" : undefined}
            message={message} model={MODELS[main].title} warningLevel={levels?.warning_level} />
          <p className="muted small">Tested on single lab cells, not on car batteries.</p>
        </section>
        <div className="tiles">
          <Tile label="Voltage" value={latest.voltage_v} unit="V" />
          <Tile label="Current" value={latest.current_a} unit="A" />
          <Tile label="Internal resistance (estimate)" value={latest.internal_resistance_mohm} digits={0} unit="mΩ" missing="Not clear yet" />
        </div>
      </div>

      {now && (
        <div className="pair">
          {Object.entries(now.models).map(([name, model]) => (
            <div className="card opinion" key={name}>
              <i className="key" style={{ background: MODELS[name].color }} />
              <strong>{MODELS[name].title}</strong>
              <LiveBadge level={model.alert} blind={isBlind(model.alert)} />
              <span className="value">{isBlind(model.alert) ? "–" : format(model.risk)}</span>
            </div>
          ))}
        </div>
      )}
      <Notes items={notes} />

      {answer && (
        <div className="pair">
          <RiskChart info={info} answer={answer} rows={rows} until={last} last={last} />
          <TimeChart title="Highest battery temperature" subtitle="Simulated" rows={rows} until={last} last={last} unit="°C"
            lines={[{ key: "temperature", name: "Temperature", color: "var(--measured)" }]} />
        </div>
      )}
      <AdapterMessages car={car} />
    </>
  );
}

export default function SimulatedVehicle() {
  const { health } = useRun();
  const { data: info } = useBackend(getModelInfo);
  const { car, error, busy, send } = useVehicle();
  const label = car?.label ?? "SIMULATED VEHICLE: invented values, not a real car";
  return (
    <>
      <div className="source" data-kind="simulated"><Tag aria-hidden="true" /><p><strong>{label}</strong></p></div>
      {error && health.state !== "offline" && <ErrorNotice title="That did not work">{error}</ErrorNotice>}
      {car?.state === "ended" && <Ended car={car} />}
      {car && car.state !== "running" && (
        <Connect again={car.state === "ended"} busy={busy} onConnect={(sensor, speed) => send(connectVehicle(sensor, speed))} />
      )}
      {car?.state === "running" && <Controls car={car} busy={busy} send={send} />}
      {car?.latest && <LiveView car={car} info={info} />}
      <p className="muted small">
        Values here are not saved to the history. The simulated car waits while this page is closed.
      </p>
    </>
  );
}
