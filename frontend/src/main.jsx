import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { HashRouter } from "react-router-dom";
import App from "./App.jsx";
import { RunProvider } from "./RunContext.jsx";
import SafetyNet from "./components/SafetyNet.jsx";
import "./styles.css";

createRoot(document.getElementById("root")).render(
  <StrictMode>
    <SafetyNet>
      <HashRouter>
        <RunProvider>
          <App />
        </RunProvider>
      </HashRouter>
    </SafetyNet>
  </StrictMode>,
);
