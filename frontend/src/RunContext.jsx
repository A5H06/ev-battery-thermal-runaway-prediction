// The recording on screen, shared by all pages: its readings, the models' answer and the chosen second.

import { createContext, useCallback, useContext, useEffect, useMemo, useRef, useState } from "react";
import { getHealth, getSample, predict } from "./api.js";
import { chartRows, stateAt } from "./helpers.js";

const RunContext = createContext(null);
export const useRun = () => useContext(RunContext);

const STORAGE_KEY = "last-recording";
const TICK_MS = 100;
const MIN_READINGS = 45;

export function RunProvider({ children }) {
  const [run, setRun] = useState(null);
  const [second, setSecond] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [speed, setSpeed] = useState(30); // seconds of recording per real second
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [health, setHealth] = useState({ state: "checking" });
  const [detail, setDetail] = useState(null);
  const newest = useRef(0);
  const workingBefore = useRef(Infinity);
  const last = run ? run.readings.length - 1 : 0;

  // Is the backend there, and do both models work?
  useEffect(() => {
    const check = () =>
      getHealth()
        .then((h) => setHealth({ state: "online", ...h }))
        .catch(() => setHealth({ state: "offline" }));
    check();
    const timer = setInterval(check, 10_000);
    return () => clearInterval(timer);
  }, []);

  // When the backend or a model comes back, the old error message is out of date.
  useEffect(() => {
    if (health.state === "checking") return;
    const working = Object.values(health.models ?? {}).filter((m) => m.available).length;
    if (working > workingBefore.current) setError(null);
    workingBefore.current = working;
  }, [health]);

  const start = useCallback(async (getRecording, save = true) => {
    const turn = ++newest.current; // if two are started quickly, only the last one is shown
    setLoading(true);
    setError(null);
    setPlaying(false);
    try {
      const recording = await getRecording();
      const { battery_id, source, readings } = recording;
      const answer = await predict({ battery_id, source, readings, save_to_history: save });
      if (turn !== newest.current) return false;
      setRun({ ...recording, answer });
      setDetail(answer);
      setSecond(readings.length - 1);
      try {
        sessionStorage.setItem(STORAGE_KEY, JSON.stringify(recording));
      } catch {
        // Too large to remember. The recording still works, but a page reload will forget it.
      }
      return true;
    } catch (e) {
      if (turn === newest.current) setError(e.message);
      return false;
    } finally {
      if (turn === newest.current) setLoading(false);
    }
  }, []);

  const loadSample = useCallback(
    (id) =>
      start(async () => {
        const s = await getSample(id);
        return { battery_id: s.id, source: s.source, readings: s.readings, title: s.title, label: s.label };
      }),
    [start],
  );

  // After a page reload, show the same recording again without saving it twice.
  useEffect(() => {
    const saved = sessionStorage.getItem(STORAGE_KEY);
    if (saved) start(async () => JSON.parse(saved), false);
  }, [start]);

  useEffect(() => {
    if (!playing) return undefined;
    const timer = setInterval(() => setSecond((s) => Math.min(last, s + (speed * TICK_MS) / 1000)), TICK_MS);
    return () => clearInterval(timer);
  }, [playing, speed, last]);

  useEffect(() => {
    if (second >= last) setPlaying(false);
  }, [second, last]);

  // The explanation belongs to one second, so ask for it again when the user stops somewhere else.
  useEffect(() => {
    if (!run || playing) return undefined;
    if (second === last) {
      setDetail(run.answer);
      return undefined;
    }
    if (second < MIN_READINGS - 1) {
      setDetail(null);
      return undefined;
    }
    let current = true;
    const timer = setTimeout(() => {
      const { battery_id, source, readings } = run;
      predict({ battery_id, source, readings: readings.slice(0, second + 1), save_to_history: false })
        .then((answer) => current && setDetail(answer))
        .catch((e) => current && setError(e.message));
    }, 250);
    return () => {
      current = false;
      clearTimeout(timer);
    };
  }, [run, second, last, playing]);

  const togglePlay = () => {
    if (!playing && second >= last) setSecond(0);
    setPlaying(!playing);
  };
  const seek = (s) => {
    setPlaying(false);
    setSecond(s);
  };

  const rows = useMemo(() => (run ? chartRows(run.answer) : []), [run]);
  const now = useMemo(() => (run ? stateAt(run.answer, second) : null), [run, second]);
  const detailIsCurrent = detail != null && detail.reading_count === second + 1;

  return (
    <RunContext.Provider
      value={{
        run, rows, now, second, last, playing, speed, loading, error, health, detail, detailIsCurrent,
        start, loadSample, togglePlay, seek, setSpeed, clearError: () => setError(null),
      }}
    >
      {children}
    </RunContext.Provider>
  );
}
