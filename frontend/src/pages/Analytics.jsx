// B. Battery analytics: every measurement and model input over time.

import { useRun } from "../RunContext.jsx";
import { NoRecording } from "../components/Basics.jsx";
import TimeChart from "../components/TimeChart.jsx";

const NOT_MEASURED = "Not measured in this recording. The NIST lab data has temperature only.";

export default function Analytics() {
  const { run, rows, second, last } = useRun();
  if (!run) return <NoRecording />;
  const empty = run.source === "sample" ? NOT_MEASURED : "Not measured in this recording.";
  const chart = { rows, until: second, last, empty };
  const line = (key, name, color = "var(--measured)") => ({ key, name, color });
  return (
    <>
      <h2 className="group">Used by the models</h2>
      <div className="pair">
        <TimeChart {...chart} title="Surface temperature" unit="°C" lines={[line("temperature", "Temperature")]} />
        <TimeChart {...chart} title="Heating rate" subtitle="How fast the surface is heating (above 0) or cooling (below 0)"
          unit="°C per second" digits={2}
          lines={[line("rate10", "Over 10 s", "var(--extra)"), line("rate30", "Over 30 s")]} />
      </div>
      <TimeChart {...chart} title="Change in heating rate" subtitle="Above 0, the heating is speeding up. This is often an early sign of trouble."
        unit="°C per second" digits={2} lines={[line("rateChange", "Change over 30 s")]} />

      <h2 className="group">Shown only, not used by the models</h2>
      <div className="three">
        <TimeChart {...chart} title="Voltage" unit="V" digits={2} lines={[line("voltage", "Voltage")]} />
        <TimeChart {...chart} title="Current" unit="A" lines={[line("current", "Current")]} />
        <TimeChart {...chart} title="Internal resistance" unit="mΩ" lines={[line("resistance", "Internal resistance")]} />
      </div>
    </>
  );
}
