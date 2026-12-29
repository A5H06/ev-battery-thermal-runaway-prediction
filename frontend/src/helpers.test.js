// Run from the frontend folder: npm test
import { describe, expect, test } from "vitest";
import { alertBlocks, calibrationFor, compareModels, explain, firstWarnings, format, percent, secondTicks, stateAt, thinOut, valueTicks } from "./helpers.js";

const flat = (value, n = 50) => Array(n).fill(value);

function answer({ xgboost = {}, lstm = {} } = {}) {
  const model = (m) => ({ risk_score: flat(5), probability_60s: flat(0.01), status: flat("Safe"), alert: flat("Safe"), ...m });
  return {
    overall: { from_model: "xgboost" },
    series: {
      second: [...Array(50).keys()], temperature_c: flat(30), heating_rate_30s: flat(0.1), voltage_v: flat(null),
      current_a: flat(null), internal_resistance_mohm: flat(null),
      models: { ...(xgboost && { xgboost: model(xgboost) }), ...(lstm && { lstm: model(lstm) }) },
    },
  };
}

test("missing values are shown as a dash, never as zero", () => {
  expect(format(null)).toBe("–");
  expect(format(undefined)).toBe("–");
  expect(percent(null)).toBe("–");
  expect(format(0)).toBe("0.0");
  expect(format(-0.001, 2)).toBe("0.00");
  expect(format(-1.25, 1)).toMatch(/^-1\.[23]$/);
  expect(percent(0.114)).toBe("11%");
});

test("the message tells a held alert from a current one", () => {
  expect(explain("Critical", "Critical")).toMatch(/within 1 minute/);
  expect(explain("Safe", "Warning")).toMatch(/This reading is Safe.*Warning alert stays on/);
  expect(explain(null, null)).toMatch(/41 readings/);
});

test("the state follows the chosen second and the main model", () => {
  const alert = flat("Safe");
  alert[45] = "Critical";
  const a = answer({ xgboost: { alert, status: alert } });
  expect(stateAt(a, 45).overall.alert).toBe("Critical");
  expect(stateAt(a, 44).overall.alert).toBe("Safe");
  expect(stateAt(a, 45).voltage).toBeNull();
});

describe("thinning long recordings", () => {
  const rows = [...Array(10_000).keys()].map((second) => ({ second }));
  test("keeps the first and last row and stays under the limit", () => {
    const thin = thinOut(rows, 1500);
    expect(thin.length).toBeLessThanOrEqual(1501);
    expect([thin[0].second, thin.at(-1).second]).toEqual([0, 9999]);
  });
  test("leaves short recordings alone", () => expect(thinOut(rows.slice(0, 900), 1500)).toHaveLength(900));
});

test("a score finds its calibration band, including the edges", () => {
  const bands = [{ from_score: 0, to_score: 5 }, { from_score: 5, to_score: 20 }, { from_score: 80, to_score: 100 }];
  expect(calibrationFor(bands, 0)).toBe(bands[0]);
  expect(calibrationFor(bands, 5)).toBe(bands[0]);
  expect(calibrationFor(bands, 100)).toBe(bands[2]);
  expect(calibrationFor(bands, null)).toBeNull();
});

test("timeline blocks end where the next one starts, and stop at the chosen second", () => {
  const changes = [{ second: 40, level: "Safe" }, { second: 424, level: "Warning" }, { second: 567, level: "Critical" }];
  expect(alertBlocks(changes, 500)).toEqual([{ from: 40, to: 424, level: "Safe" }, { from: 424, to: 501, level: "Warning" }]);
  expect(alertBlocks(changes, 10)).toEqual([]);
});

test("comparing the models", () => {
  const alert = flat("Safe");
  alert[48] = alert[49] = "Warning";
  const result = compareModels(answer({ lstm: { alert, risk_score: flat(7) } }), 49);
  expect(result).toEqual({ sameShare: 0.8, averageGap: 2, firstAlert: { xgboost: null, lstm: 48 } });
  expect(compareModels(answer({ lstm: null }), 49)).toBeNull();
});

test("axis ticks are round numbers", () => {
  expect(secondTicks(635)).toEqual([0, 200, 400, 600]);
  expect(secondTicks(44)).toEqual([0, 10, 20, 30, 40]);
  expect(valueTicks([24.1, null, 201.4])).toEqual([0, 50, 100, 150, 200, 250]);
  expect(valueTicks([-0.31, 1.09])).toEqual([-0.5, 0, 0.5, 1, 1.5]);
  expect(valueTicks([2.81, 3.95])).toEqual([2.5, 3, 3.5, 4]);
  expect(valueTicks([25, 25])).toEqual([25, 30]);
});

test("the first warning is counted back from the last reading", () => {
  const model = (...changes) => ({ available: true, alert_changes: changes.map(([second, level]) => ({ second, level })) });
  const models = { xgboost: model([40, "Safe"], [60, "Warning"], [80, "Critical"]), lstm: model([40, "Safe"]) };
  expect(firstWarnings({ reading_count: 101, models })).toEqual([{ name: "xgboost", before: 40 }, { name: "lstm", before: null }]);
  expect(firstWarnings({ reading_count: 101, models: { ...models, lstm: { available: false } } })).toHaveLength(1);
});
