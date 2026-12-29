// A line chart over time. All of them share one crosshair, and each has a table view.

import { useMemo, useState } from "react";
import { CartesianGrid, Line, LineChart, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { format, secondTicks, thinOut, valueTicks } from "../helpers.js";
import { Card } from "./Basics.jsx";

function Tip({ active, payload, label, unit, digits }) {
  if (!active || !payload?.length) return null;
  return (
    <div className="tip">
      <p className="muted">{label.toLocaleString("en")} s</p>
      {payload.map((p) => (
        <p key={p.dataKey}><i className="key" style={{ background: p.stroke }} /><strong>{format(p.value, digits)} {unit}</strong> {p.name}</p>
      ))}
    </div>
  );
}

function ValueTable({ rows, lines, unit, digits }) {
  return (
    <div className="table-scroll" tabIndex={0}>
      <table>
        <thead><tr><th>Second</th>{lines.map((l) => <th key={l.key}>{l.name}{unit && ` (${unit})`}</th>)}</tr></thead>
        <tbody>
          {thinOut(rows, 120).map((r) => (
            <tr key={r.second}><td>{r.second}</td>{lines.map((l) => <td key={l.key}>{format(r[l.key], digits)}</td>)}</tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

/**
 * lines:  [{ key, name, color }]
 * levels: [{ value, label, below }]  dashed reference lines
 * ticks:  numbers on the value axis. Without it they fit the whole recording, so the axis stays still during a replay.
 */
export default function TimeChart({ title, subtitle, rows, until, last, lines, levels = [], unit = "", digits = 1, ticks, empty }) {
  const [asTable, setAsTable] = useState(false);
  const measured = lines.some((l) => rows.some((r) => r[l.key] != null));
  const keys = lines.map((l) => l.key).join();
  const marks = useMemo(() => ticks ?? (measured ? valueTicks(rows.flatMap((r) => keys.split(",").map((k) => r[k]))) : []), [rows, keys, measured, ticks]);
  if (!measured) {
    return <Card title={title} subtitle={subtitle}><p className="empty-chart">{empty ?? "No values in this recording."}</p></Card>;
  }
  const shown = rows.filter((r) => r.second <= until);
  return (
    <Card title={title} subtitle={subtitle}
      action={<button className="quiet" onClick={() => setAsTable(!asTable)}>{asTable ? "Show chart" : "Show table"}</button>}>
      {lines.length > 1 && (
        <ul className="legend">{lines.map((l) => <li key={l.key}><i className="key" style={{ background: l.color }} />{l.name}</li>)}</ul>
      )}
      {asTable ? <ValueTable rows={shown} lines={lines} unit={unit} digits={digits} /> : (
        <div className="plot">
          <ResponsiveContainer width="100%" height="100%">
            <LineChart data={shown} syncId="recording" margin={{ top: 8, right: 12, bottom: 0, left: 0 }}>
              <CartesianGrid stroke="var(--grid)" vertical={false} />
              <XAxis dataKey="second" type="number" domain={[0, last]} ticks={secondTicks(last)} stroke="var(--axis)"
                tick={{ fill: "var(--muted)" }} tickFormatter={(s) => `${s} s`} tickLine={false} />
              <YAxis domain={[marks[0], marks.at(-1)]} ticks={marks} width={48} stroke="var(--axis)" axisLine={false} tickLine={false} tick={{ fill: "var(--muted)" }}
                tickFormatter={(v) => v.toLocaleString("en", { maximumFractionDigits: 2 })} />
              {levels.map((l) => (
                <ReferenceLine key={l.label} y={l.value} stroke="var(--muted)" strokeWidth={1.5} strokeDasharray="6 4"
                  label={{ value: l.label, position: l.below ? "insideTopLeft" : "insideBottomLeft", fill: "var(--muted)", fontSize: 12 }} />
              ))}
              <Tooltip content={<Tip unit={unit} digits={digits} />} cursor={{ stroke: "var(--muted)" }} isAnimationActive={false} />
              {lines.map((l) => (
                <Line key={l.key} dataKey={l.key} name={l.name} stroke={l.color} strokeWidth={2} dot={false}
                  activeDot={{ r: 4, stroke: "var(--card)", strokeWidth: 2 }} isAnimationActive={false} />
              ))}
            </LineChart>
          </ResponsiveContainer>
        </div>
      )}
    </Card>
  );
}
