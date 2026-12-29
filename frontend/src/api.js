// All calls to the backend go through this file.

// The finished dashboard comes from the backend itself, so it needs no address. "npm run dev" uses another port.
const API = import.meta.env.DEV ? "http://127.0.0.1:8000" : "";

export class ApiError extends Error {
  constructor(message, offline = false) {
    super(message);
    this.offline = offline;
  }
}

async function call(path, options) {
  let response;
  try {
    response = await fetch(API + path, options);
  } catch {
    throw new ApiError("The backend is not running. Start it with: python run.py", true);
  }
  const body = await response.json().catch(() => null);
  if (response.status === 404 && body?.detail === "Not Found") {
    throw new ApiError("The running backend is older than this page. Stop it with Ctrl+C, then start it again.");
  }
  if (!response.ok) {
    throw new ApiError(typeof body?.detail === "string" ? body.detail : `The backend answered with error ${response.status}.`);
  }
  return body;
}

export const getHealth = () => call("/health");
export const getModelInfo = () => call("/model-info");
export const getComparison = () => call("/model-comparison");
export const getSamples = () => call("/samples");
export const getSample = (id) => call(`/samples/${encodeURIComponent(id)}`);

export function getHistory(filters) {
  const given = Object.entries(filters).filter(([, value]) => value !== "" && value !== false && value != null);
  return call(`/history?${new URLSearchParams(given)}`);
}

const post = (path, body) =>
  call(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });

export const predict = (request) => post("/predict/compare", request);

// The simulated vehicle
export const getVehicle = () => call("/vehicle");
export const connectVehicle = (sensor, speed) => post("/vehicle/connect", { sensor, speed });
export const controlVehicle = (change) => post("/vehicle/control", change);
export const disconnectVehicle = () => post("/vehicle/disconnect", {});

export function checkCsv(file) {
  const form = new FormData();
  form.append("file", file);
  return call("/data/check-csv", { method: "POST", body: form });
}
