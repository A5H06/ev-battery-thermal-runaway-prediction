import { useEffect } from "react";
import { NavLink, Route, Routes, useLocation } from "react-router-dom";
import { Activity, BatteryCharging, Bell, BrainCircuit, Car, GitCompareArrows, History, LayoutDashboard, Upload } from "lucide-react";
import { useRun } from "./RunContext.jsx";
import { MODELS } from "./helpers.js";
import { ErrorNotice } from "./components/Basics.jsx";
import { ReplayBar, SourceBanner } from "./components/Recording.jsx";
import Dashboard from "./pages/Dashboard.jsx";
import Analytics from "./pages/Analytics.jsx";
import Prediction from "./pages/Prediction.jsx";
import Comparison from "./pages/Comparison.jsx";
import Alerts from "./pages/Alerts.jsx";
import DataUpload from "./pages/DataUpload.jsx";
import PredictionHistory from "./pages/PredictionHistory.jsx";
import SimulatedVehicle from "./pages/SimulatedVehicle.jsx";

// `replay` pages follow the second chosen in the replay bar. An `own` page does not show the loaded recording.
const PAGES = [
  { path: "/", title: "Dashboard", icon: LayoutDashboard, page: Dashboard, replay: true },
  { path: "/analytics", title: "Battery analytics", icon: Activity, page: Analytics, replay: true },
  { path: "/prediction", title: "AI prediction", icon: BrainCircuit, page: Prediction, replay: true },
  { path: "/comparison", title: "Model comparison", icon: GitCompareArrows, page: Comparison },
  { path: "/alerts", title: "Alert centre", icon: Bell, page: Alerts, replay: true },
  { path: "/upload", title: "Data upload", icon: Upload, page: DataUpload },
  { path: "/history", title: "Prediction history", icon: History, page: PredictionHistory },
  { path: "/vehicle", title: "Simulated vehicle", icon: Car, page: SimulatedVehicle, own: true },
];

function ModelStatus({ health }) {
  if (health.state === "checking") return <p className="muted">Connecting to the backend…</p>;
  if (health.state === "offline") return <p><i className="dot off" />Backend offline</p>;
  return (
    <>
      {Object.entries(health.models).map(([name, model]) => (
        <p key={name} title={model.problem ?? undefined}>
          <i className={model.available ? "dot on" : "dot off"} />
          {MODELS[name].title} {model.available ? "ready" : "unavailable"}
        </p>
      ))}
      {!health.history_available && <p><i className="dot off" />History unavailable</p>}
    </>
  );
}

export default function App() {
  const { run, health, error, clearError } = useRun();
  const { pathname } = useLocation();
  const current = PAGES.find((p) => p.path === pathname) ?? PAGES[0];

  useEffect(() => {
    document.title = `${current.title} · EV Battery Early Warning`;
    document.querySelector("nav a.active")?.scrollIntoView({ inline: "center", block: "nearest" }); // for the phone menu
    window.scrollTo(0, 0);
  }, [current]);

  return (
    <div className="app">
      <aside className="sidebar">
        <div className="brand">
          <BatteryCharging aria-hidden="true" />
          <span>EV Battery{" "}<br />Early Warning</span>
        </div>
        <nav aria-label="Pages">
          {PAGES.map(({ path, title, icon: Icon }) => (
            <NavLink key={path} to={path} end>
              <Icon aria-hidden="true" />
              {title}
            </NavLink>
          ))}
        </nav>
        <div className="model-status" aria-live="polite"><ModelStatus health={health} /></div>
      </aside>

      <main>
        {run && !current.own && <SourceBanner />}
        {health.state === "offline" && (
          <ErrorNotice title="The backend is not running">
            Open a terminal in the project folder and run <code>python run.py</code>. This page reconnects by itself.
          </ErrorNotice>
        )}
        {error && health.state !== "offline" && <ErrorNotice title="That did not work" onClose={clearError}>{error}</ErrorNotice>}
        <h1>{current.path === "/" ? "EV Battery Thermal Runaway Early Warning" : current.title}</h1>
        {run && current.replay && <ReplayBar />}
        <Routes>
          {PAGES.map(({ path, page: Page }) => <Route key={path} path={path} element={<Page />} />)}
          <Route path="*" element={<Dashboard />} />
        </Routes>
        <footer>College research prototype, tested only on single cells heated in a lab. Do not use it for real safety decisions.</footer>
      </main>
    </div>
  );
}
