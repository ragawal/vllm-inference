
#!/usr/bin/env python3
"""
Task 6: Ollama Multi-User Throughput Under Load

Stress-test the Ollama server with concurrent requests.
Measure aggregate throughput, latency, success rate,
and Ollama server-side inference metrics.
"""

import os
import json
import time
import asyncio
import statistics

import aiohttp
import requests


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

MODEL_NAME = "smollm:135m"

# If Ollama runs on Windows and this script runs in WSL NAT,
# replace localhost with the reachable Windows host IP.
OLLAMA_URL = os.getenv(
    "OLLAMA_HOST_URL",
    "http://localhost:11434"
).rstrip("/")

MAX_TOKENS = 50
TEMPERATURE = 0.7

CONCURRENT_USERS = [1, 5, 10, 20]

REQUEST_TIMEOUT = 300


# --------------------------------------------------
# SEND A SINGLE REQUEST
# --------------------------------------------------

async def send_request(session, url, model, prompt):
    """Send one Ollama generation request and return metrics."""

    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "keep_alive": "5m",
        "options": {
            "temperature": TEMPERATURE,
            "num_predict": MAX_TOKENS,
        },
    }

    start = time.perf_counter()

    try:
        async with session.post(
            f"{url}/api/generate",
            json=payload,
        ) as resp:

            end = time.perf_counter()

            try:
                data = await resp.json()
            except Exception:
                data = {}

            latency = time.perf_counter() - start

            if resp.status != 200:
                return {
                    "latency": latency,
                    "tokens": 0,
                    "success": False,
                    "error": f"HTTP {resp.status}: {str(data)[:200]}",
                }

            generated_tokens = data.get("eval_count", 0)

            eval_duration = data.get("eval_duration", 0)
            total_duration = data.get("total_duration", 0)

            return {
                "latency": latency,
                "tokens": generated_tokens,
                "generation_duration": eval_duration / 1e9,
                "server_duration": total_duration / 1e9,
                "success": True,
            }

    except Exception as e:
        return {
            "latency": time.perf_counter() - start,
            "tokens": 0,
            "success": False,
            "error": str(e),
        }


# --------------------------------------------------
# RUN CONCURRENT LOAD TEST
# --------------------------------------------------

async def run_load_test(url, model, prompts, num_concurrent):
    """Run requests concurrently against Ollama."""

    timeout = aiohttp.ClientTimeout(total=REQUEST_TIMEOUT)

    connector = aiohttp.TCPConnector(
        limit=num_concurrent
    )

    async with aiohttp.ClientSession(
        timeout=timeout,
        connector=connector,
    ) as session:

        tasks = []

        for i in range(num_concurrent):
            prompt = prompts[i % len(prompts)]

            tasks.append(
                send_request(
                    session,
                    url,
                    model,
                    prompt,
                )
            )

        start_time = time.perf_counter()

        results = await asyncio.gather(*tasks)

        total_time = time.perf_counter() - start_time

    return results, total_time


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():

    print("=" * 70)
    print("Task 6: Ollama Multi-User Throughput Under Load")
    print("=" * 70)

    print(f"\nServer: {OLLAMA_URL}")
    print(f"Model: {MODEL_NAME}")

    # Verify Ollama server
    try:
        response = requests.get(
            f"{OLLAMA_URL}/api/tags",
            timeout=5,
        )
        response.raise_for_status()

        models = response.json().get("models", [])

        available_models = [
            m.get("name", "") for m in models
        ]

        if not any(
            name == MODEL_NAME
            or name.split(":")[0] == MODEL_NAME.split(":")[0]
            for name in available_models
        ):
            print(f"\nERROR: Model {MODEL_NAME} not found.")
            print("Available models:", available_models)
            return

    except Exception as e:
        print("\nERROR: Cannot connect to Ollama.")
        print(f"Details: {e}")
        print("Check that Ollama is running and OLLAMA_HOST_URL is correct.")
        return

    print("Ollama server is healthy.")

    print("-" * 70)

    # Diverse prompts to simulate real users
    prompts = [
        "What is machine learning?",
        "Explain neural networks briefly.",
        "How does a transformer model work?",
        "What is natural language processing?",
        "Describe deep learning in one paragraph.",
        "What are tokens in the context of LLMs?",
        "How is AI used in healthcare?",
        "What is the difference between AI and ML?",
        "Explain what fine-tuning means.",
        "What is transfer learning?",
    ]

    print(f"\nLoad test plan: {CONCURRENT_USERS} concurrent users")
    print(f"Each user sends 1 request with num_predict={MAX_TOKENS}\n")

    results_table = []

    for num_users in CONCURRENT_USERS:

        print(
            f"  Testing with {num_users} concurrent user(s)...",
            end=" ",
            flush=True,
        )

        test_results, total_time = asyncio.run(
            run_load_test(
                OLLAMA_URL,
                MODEL_NAME,
                prompts,
                num_users,
            )
        )

        successful = [
            r for r in test_results if r["success"]
        ]

        failed = [
            r for r in test_results if not r["success"]
        ]

        total_tokens = sum(
            r["tokens"] for r in successful
        )

        latencies = [
            r["latency"] for r in successful
        ]

        avg_latency = (
            statistics.mean(latencies)
            if latencies else 0
        )

        median_latency = (
            statistics.median(latencies)
            if latencies else 0
        )

        p95_latency = (
            sorted(latencies)[
                min(
                    len(latencies) - 1,
                    int(0.95 * len(latencies))
                )
            ]
            if latencies else 0
        )

        # Aggregate throughput across all concurrent requests
        throughput = (
            total_tokens / total_time
            if total_time > 0 else 0
        )

        # Average Ollama generation speed per request
        generation_durations = [
            r["generation_duration"]
            for r in successful
            if r["generation_duration"] > 0
        ]

        avg_generation_tps = (
            statistics.mean([
                r["tokens"] / r["generation_duration"]
                for r in successful
                if r["generation_duration"] > 0
            ])
            if generation_durations else 0
        )

        success_rate = (
            len(successful) / len(test_results) * 100
            if test_results else 0
        )

        results_table.append({
            "users": num_users,
            "total_tokens": total_tokens,
            "total_time": round(total_time, 4),
            "throughput": round(throughput, 2),
            "avg_latency": round(avg_latency, 4),
            "median_latency": round(median_latency, 4),
            "p95_latency": round(p95_latency, 4),
            "avg_generation_tps": round(avg_generation_tps, 2),
            "success_rate": round(success_rate, 2),
        })

        print(
            f"done ({throughput:.1f} tok/s, "
            f"{avg_latency:.2f}s avg latency)"
        )

        if failed:
            print(
                f"    WARNING: {len(failed)} request(s) failed."
            )
            print(
                f"    First error: {failed[0].get('error', 'unknown')}"
            )

    # --------------------------------------------------
    # RESULTS TABLE
    # --------------------------------------------------

    print("\n--- OLLAMA LOAD TEST RESULTS ---")

    print(
        f"{'Users':>6} "
        f"{'Tokens':>8} "
        f"{'Time':>9} "
        f"{'Throughput':>13} "
        f"{'Avg Latency':>13} "
        f"{'P95 Latency':>13} "
        f"{'Success':>9}"
    )

    print("-" * 80)

    for r in results_table:

        print(
            f"{r['users']:>6} "
            f"{r['total_tokens']:>8} "
            f"{r['total_time']:>8.2f}s "
            f"{r['throughput']:>9.1f} tok/s "
            f"{r['avg_latency']:>10.2f}s "
            f"{r['p95_latency']:>10.2f}s "
            f"{r['success_rate']:>8.0f}%"
        )

    # --------------------------------------------------
    # SCALING ANALYSIS
    # --------------------------------------------------

    if len(results_table) >= 2:

        baseline = results_table[0]

        peak = max(
            results_table,
            key=lambda r: r["throughput"],
        )

        scaling = (
            peak["throughput"] / baseline["throughput"]
            if baseline["throughput"] > 0 else 0
        )

        print("\n--- SCALING ANALYSIS ---")

        print(
            f"  Baseline (1 user): "
            f"{baseline['throughput']:.1f} tok/s"
        )

        print(
            f"  Peak ({peak['users']} users): "
            f"{peak['throughput']:.1f} tok/s"
        )

        print(
            f"  Scaling factor: {scaling:.2f}x"
        )

    # --------------------------------------------------
    # SAVE RESULTS
    # --------------------------------------------------

    os.makedirs("./results", exist_ok=True)

    with open(
        "./results/ollama_load_test_results.json",
        "w",
    ) as f:

        json.dump(results_table, f, indent=2)

    # --------------------------------------------------
    # KEY INSIGHT
    # --------------------------------------------------

    print("\n" + "=" * 70)

    print("KEY INSIGHT:")

    print("- Ollama exposes a simple HTTP API for concurrent inference.")
    print("- Aggregate throughput measures total generated tokens per second.")
    print("- Per-request latency captures the user experience.")
    print("- Concurrent requests may be queued or processed in parallel.")
    print("- Ollama performance depends on its parallelism configuration.")

    print("=" * 70)

    with open(
        "./results/task6_ollama_complete.txt",
        "w",
    ) as f:
        f.write("TASK_6_OLLAMA_COMPLETE\n")

    print("\nOllama Task 6 Complete!")


if __name__ == "__main__":
    main()

