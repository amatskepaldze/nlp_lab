"""
LLM Inference Benchmark Script
Laboratory Work 2 - Cyberphysical Systems

This script sends multiple requests to Ollama API and saves results to CSV.
"""

import requests
import csv
import time
import json
from datetime import datetime
from typing import Dict, List, Any


def send_request(
    model: str,
    prompt: str,
    base_url: str = "http://localhost:11434"
) -> Dict[str, Any]:
    """
    Send a single request to Ollama API and return response with metrics.
    
    Args:
        model: Model name to use for inference
        prompt: Input prompt text
        base_url: Ollama server base URL
        
    Returns:
        Dictionary containing response text and performance metrics
    """
    start_time = time.time()
    
    try:
        response = requests.post(
            f"{base_url}/api/generate",
            json={
                "model": model,
                "prompt": prompt,
                "stream": False
            },
            timeout=60
        )
        response.raise_for_status()
        data = response.json()
        
        end_time = time.time()
        
        return {
            "success": True,
            "response": data.get("response", ""),
            "response_length": len(data.get("response", "")),
            "generation_time": end_time - start_time,
            "total_duration": data.get("total_duration", 0),
            "eval_count": data.get("eval_count", 0),
            "error": None
        }
        
    except requests.exceptions.ConnectionError as e:
        return {
            "success": False,
            "response": "",
            "response_length": 0,
            "generation_time": 0,
            "total_duration": 0,
            "eval_count": 0,
            "error": f"Connection error: {str(e)}"
        }
    except Exception as e:
        return {
            "success": False,
            "response": "",
            "response_length": 0,
            "generation_time": 0,
            "total_duration": 0,
            "eval_count": 0,
            "error": str(e)
        }


def check_server(base_url: str = "http://localhost:11434") -> bool:
    """
    Check if Ollama server is running and accessible.
    
    Args:
        base_url: Ollama server base URL
        
    Returns:
        True if server is accessible, False otherwise
    """
    try:
        response = requests.get(f"{base_url}/api/tags", timeout=5)
        return response.status_code == 200
    except requests.exceptions.ConnectionError:
        return False


def get_test_prompts() -> List[str]:
    """
    Return a list of test prompts for benchmarking.
    
    Returns:
        List of 10 test prompts in Russian
    """
    return [
        "Что такое искусственный интеллект?",
        "Объясни принцип работы нейронных сетей.",
        "Какие бывают типы машинного обучения?",
        "Что такое глубокое обучение?",
        "Расскажи о применении NLP в реальной жизни.",
        "Что такое компьютерное зрение?",
        "Какие языки программирования используются для ИИ?",
        "Что такое большая языковая модель?",
        "Как работает трансформер архитектура?",
        "Что такое генеративный ИИ?"
    ]


def save_results_to_csv(
    results: List[Dict[str, Any]],
    output_path: str
) -> None:
    """
    Save benchmark results to CSV file.
    
    Args:
        results: List of result dictionaries
        output_path: Path to output CSV file
    """
    fieldnames = [
        "request_id",
        "prompt",
        "success",
        "response",
        "response_length",
        "generation_time",
        "total_duration",
        "eval_count",
        "error"
    ]
    
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)


def run_benchmark(
    model: str = "qwen2.5:0.5b",
    num_requests: int = 10,
    output_path: str = "results/report.csv",
    base_url: str = "http://localhost:11434"
) -> Dict[str, Any]:
    """
    Run benchmark with multiple requests and save results.
    
    Args:
        model: Model name to use for inference
        num_requests: Number of requests to send
        output_path: Path to save CSV results
        base_url: Ollama server base URL
        
    Returns:
        Summary statistics dictionary
    """
    print("=" * 60)
    print("LLM Inference Benchmark - Laboratory Work 2")
    print("=" * 60)
    
    # Check server
    print(f"\n[1] Checking Ollama server at {base_url}...")
    if not check_server(base_url):
        print("✗ Ollama server is not running!")
        print("  Start it with: ollama serve")
        return {"success": False}
    print("✓ Ollama server is running")
    
    # Get prompts
    prompts = get_test_prompts()[:num_requests]
    print(f"\n[2] Sending {len(prompts)} requests to model '{model}'...")
    print("-" * 60)
    
    results = []
    successful_requests = 0
    total_generation_time = 0
    
    for i, prompt in enumerate(prompts, 1):
        print(f"[{i}/{num_requests}] Sending request...", end=" ")
        
        result = send_request(model, prompt, base_url)
        result["request_id"] = i
        result["prompt"] = prompt
        results.append(result)
        
        if result["success"]:
            successful_requests += 1
            total_generation_time += result["generation_time"]
            print(f"✓ OK ({result['generation_time']:.2f}s, {result['response_length']} chars)")
        else:
            print(f"✗ FAILED: {result['error']}")
    
    print("-" * 60)
    
    # Save results
    print(f"\n[3] Saving results to {output_path}...")
    save_results_to_csv(results, output_path)
    print("✓ Results saved")
    
    # Calculate summary
    summary = {
        "success": True,
        "total_requests": num_requests,
        "successful_requests": successful_requests,
        "failed_requests": num_requests - successful_requests,
        "success_rate": successful_requests / num_requests * 100,
        "total_generation_time": total_generation_time,
        "avg_generation_time": total_generation_time / successful_requests if successful_requests > 0 else 0,
        "output_file": output_path
    }
    
    # Print summary
    print("\n" + "=" * 60)
    print("BENCHMARK SUMMARY")
    print("=" * 60)
    print(f"Total requests:      {summary['total_requests']}")
    print(f"Successful:          {summary['successful_requests']}")
    print(f"Failed:              {summary['failed_requests']}")
    print(f"Success rate:        {summary['success_rate']:.1f}%")
    print(f"Total time:          {summary['total_generation_time']:.2f}s")
    print(f"Avg time per request: {summary['avg_generation_time']:.2f}s")
    print(f"Results saved to:    {summary['output_file']}")
    print("=" * 60)
    
    return summary


def main():
    """Main entry point for the benchmark script."""
    # Ensure results directory exists
    import os
    os.makedirs("results", exist_ok=True)
    
    # Run benchmark
    summary = run_benchmark(
        model="qwen2.5:0.5b",
        num_requests=10,
        output_path="results/report.csv"
    )
    
    if summary.get("success"):
        print("\n✓ Benchmark completed successfully!")
    else:
        print("\n✗ Benchmark failed!")


if __name__ == "__main__":
    main()
