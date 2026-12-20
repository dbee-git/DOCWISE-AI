import json
import time
import statistics
import math
import subprocess
from pathlib import Path

URL = "http://127.0.0.1:8767/api/extract"

engines = [
    "rules",
    "linear",
    "hybrid",
    "real-hashed",
    "transformer",
    "transformer-rules"
]

results = {}
runs = 50

def predict(engine):
    start = time.perf_counter()
    response = subprocess.run(
        [
            "curl", "-fsS", "--max-time", "30",
            URL,
            "-F", "file=@samples/example.pdf",
            "-F", f"engine={engine}"
        ],
        capture_output=True,
        check=True
    )
    elapsed = (time.perf_counter() - start) * 1000
    return elapsed, json.loads(response.stdout)

for engine in engines:
    print(f"\nTesting {engine}...", flush=True)
    times = []
    errors = 0
    fields = {}

    for _ in range(3):
        predict(engine)

    for i in range(runs):
        try:
            latency, data = predict(engine)
            fields = {
                k: v.get("value")
                for k, v in data["fields"].items()
            }
            times.append(latency)
        except Exception as e:
            errors += 1
            print(str(e))

    if not times:
        results[engine] = {"errors": errors}
        continue

    times.sort()

    results[engine] = {
        "requests": runs,
        "successful": len(times),
        "errors": errors,
        "average_ms": round(statistics.mean(times), 2),
        "p50_ms": round(statistics.median(times), 2),
        "p95_ms": round(times[math.ceil(.95 * len(times))-1], 2),
        "min_ms": round(min(times), 2),
        "max_ms": round(max(times), 2),
        "last_extracted_fields": fields
    }

    print(json.dumps(results[engine], indent=2))

Path("reports").mkdir(exist_ok=True)
Path("reports/api-benchmark.json").write_text(
    json.dumps({
        "method": "Sequential localhost requests including curl startup",
        "sample": "samples/example.pdf",
        "warmups_per_engine": 3,
        "results": results
    }, indent=2)
)

print("\nBenchmark completed successfully.")
