// Small functions without any page code, so they are easy to test (see helpers.test.js).

export const MODELS = {
  xgboost: { title: "XGBoost", color: "var(--xgboost)" },
  lstm: { title: "LSTM", color: "var(--lstm)" },
};
export const SOURCES = { sample: "Lab sample", simulated: "Simulated", csv: "CSV file", manual: "API request" };
export const FIRST_PREDICTION = 40; // the models need 41 readings
export const CLEAR_AFTER_S = 30;

const MESSAGES = {
  Safe: "Low risk of ignition within 3 minutes.",
  Warning: "Raised risk of ignition within 3 minutes.",
  Critical: "Raised risk of ignition within 1 minute.",
};

/** One sentence about the alert. `status` is this second, `alert` is the steady level. */
export function explain(status, alert) {
  if (!alert) return `Collecting data. The first prediction needs ${FIRST_PREDICTION + 1} readings.`;
  if (status === alert) return MESSAGES[alert];
  return `This reading is ${status}. The ${alert} alert stays on until the risk has been lower for ${CLEAR_AFTER_S} seconds.`;
}

export function format(value, digits = 1) {
  if (value == null || Number.isNaN(value)) return "–";
  const rounded = Number(value.toFixed(digits)) || 0; // "|| 0" turns -0 into 0
  return rounded.toLocaleString("en", { minimumFractionDigits: digits, maximumFractionDigits: digits });
}

export const percent = (share, digits = 0) => (share == null ? "–" : `${format(share * 100, digits)}%`);

/** Everything the dashboard shows for one second of a recording. */
export function stateAt(answer, second) {
  const { series, overall } = answer;
  const models = {};
  for (const [name, values] of Object.entries(series.models)) {
    models[name] = { risk: values.risk_score[second], oneMinute: values.probability_60s[second], status: values.status[second], alert: values.alert[second] };
  }
  const main = models[overall.from_model];
  return {
    models,
    overall: { ...main, model: overall.from_model, message: explain(main.status, main.alert) },
    temperature: series.temperature_c[second],
    heatingRate: series.heating_rate_30s[second],
    voltage: series.voltage_v[second],
    current: series.current_a[second],
    resistance: series.internal_resistance_mohm[second],
  };
}

/** Keeps every nth row and always the last one, so long files stay fast to draw. */
export function thinOut(rows, most) {
  const step = Math.ceil(rows.length / most);
  return step <= 1 ? rows : rows.filter((_, i) => i % step === 0 || i === rows.length - 1);
}

/** One row per second, in the form the charts need. */
export function chartRows(answer) {
  const s = answer.series;
  const rows = s.second.map((second, i) => ({
    second,
    temperature: s.temperature_c[i],
    voltage: s.voltage_v[i],
    current: s.current_a[i],
    resistance: s.internal_resistance_mohm[i],
    rate10: s.heating_rate_10s[i],
    rate30: s.heating_rate_30s[i],
    rateChange: s.heating_rate_change[i],
    xgboost: s.models.xgboost?.risk_score[i],
    lstm: s.models.lstm?.risk_score[i],
  }));
  return thinOut(rows, 1500);
}

/** Round tick positions from 0 to `last`. */
export function secondTicks(last, count = 6) {
  const step = [10, 20, 50, 100, 200, 500, 1000, 2000].find((s) => last / s <= count) ?? 5000;
  return Array.from({ length: Math.floor(last / step) + 1 }, (_, i) => i * step);
}

/** Round tick positions that cover all values. */
export function valueTicks(values, count = 5) {
  const real = values.filter((v) => v != null);
  const low = Math.min(...real), high = Math.max(...real);
  const rough = (high - low || Math.abs(high) || 1) / count;
  const power = 10 ** Math.floor(Math.log10(rough));
  const step = [1, 2, 5, 10].map((m) => m * power).find((s) => s >= rough * 0.999);
  const first = Math.floor(low / step + 1e-9), last = Math.max(first + 1, Math.ceil(high / step - 1e-9));
  return Array.from({ length: last - first + 1 }, (_, i) => Number(((first + i) * step).toPrecision(12)));
}

/** What really happened in the lab when a model gave this score. */
export const calibrationFor = (rows, score) =>
  score == null ? null : (rows.find((r) => score <= r.to_score) ?? null);

/** Turns alert changes into blocks for the timeline: [{from, to, level}]. */
export function alertBlocks(changes, second) {
  return changes
    .filter((c) => c.second <= second)
    .map((c, i, all) => ({ from: c.second, to: all[i + 1]?.second ?? second + 1, level: c.level }));
}

/** How many seconds before the last reading each model first raised an alert. Null if it never did. */
export function firstWarnings(answer) {
  return Object.entries(answer.models).filter(([, m]) => m.available).map(([name, m]) => {
    const first = m.alert_changes.find((c) => c.level !== "Safe");
    return { name, before: first ? answer.reading_count - 1 - first.second : null };
  });
}

/** How alike the two models were over a recording, up to one second. Null if one is missing. */
export function compareModels(answer, second) {
  const { xgboost, lstm } = answer.series.models;
  if (!xgboost || !lstm) return null;
  let same = 0, gap = 0, count = 0;
  const first = { xgboost: null, lstm: null };
  for (let i = FIRST_PREDICTION; i <= second; i++) {
    count += 1;
    same += xgboost.alert[i] === lstm.alert[i];
    gap += Math.abs(xgboost.risk_score[i] - lstm.risk_score[i]);
    if (xgboost.alert[i] !== "Safe") first.xgboost ??= i;
    if (lstm.alert[i] !== "Safe") first.lstm ??= i;
  }
  return count ? { sameShare: same / count, averageGap: gap / count, firstAlert: first } : null;
}
