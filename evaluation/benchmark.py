"""Speed, memory and size of both models on this computer (under a minute).

Run from the project folder, with other programs closed:
    python evaluation/benchmark.py

Each model is measured in its own fresh process, so one cannot affect the other.
"""
import json
import subprocess
import sys
import time
from importlib import import_module
from importlib.util import find_spec
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUTPUT = ROOT / "evaluation/comparison/benchmark.json"
MODELS = {"XGBoost": ("xgboost_model", "xgboost"), "LSTM": ("lstm_model", "torch")}
REPEATS = 200


def folder_mb(path: Path) -> float:
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) / 1e6


def measure(package: str, library: str) -> dict:
    """Runs inside a fresh process."""
    import psutil

    start = time.perf_counter()
    predict = import_module(f"{package}.predict").predict
    readings = [25 + 0.4 * second for second in range(300)]      # five minutes of steady heating
    predict(readings)
    first = time.perf_counter() - start
    times = []
    for _ in range(REPEATS):
        start = time.perf_counter()
        predict(readings)
        times.append((time.perf_counter() - start) * 1000)
    times.sort()
    memory = psutil.Process().memory_info().rss / 1e6

    train = import_module(f"{package}.train")
    start = time.perf_counter()
    if package == "xgboost_model":
        from xgboost_model.preprocessing import CRITICAL_TARGET, WARNING_TARGET, load_training_data
        from xgboost_model.predict import load_models
        config, data = load_models()[0], load_training_data()
        start = time.perf_counter()
        for name, target in (("warning", WARNING_TARGET), ("critical", CRITICAL_TARGET)):
            train.make_model(config["settings"], config["features"], config[name]["n_trees"]) \
                .fit(data[config["features"]], data[target])
    else:
        from lstm_model.preprocessing import TARGETS, load_training_rows, windows_for
        from lstm_model.predict import load_model
        config, rows = load_model()[0], load_training_rows()
        windows = windows_for(rows, config["settings"]["window"])
        start = time.perf_counter()
        train.fit_group(windows, rows[TARGETS].to_numpy(), config["settings"], config["epochs"])
    return {
        "median_prediction_ms": round(times[len(times) // 2], 1),
        "slowest_5_percent_ms": round(times[int(len(times) * 0.95)], 1),
        "start_up_s": round(first, 1),
        "memory_mb": round(memory),
        "final_training_s": round(time.perf_counter() - start, 1),
        "saved_model_kb": round(folder_mb(ROOT / package / "saved_model") * 1000),
        "library_mb": round(folder_mb(Path(find_spec(library).origin).parent)),
    }


def main() -> None:
    results = {}
    for name, (package, library) in MODELS.items():
        run = subprocess.run([sys.executable, __file__, package, library], capture_output=True, text=True, check=True)
        results[name] = json.loads(run.stdout.strip().splitlines()[-1])
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(results, indent=2))
    for key in results["XGBoost"]:
        print(f"{key:<24}" + "".join(f"{name}: {r[key]:<12}" for name, r in results.items()))


if __name__ == "__main__":
    if len(sys.argv) > 1:
        print(json.dumps(measure(*sys.argv[1:])))
    else:
        main()
