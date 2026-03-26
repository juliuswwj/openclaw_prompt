import json
import os
import glob
import time
import requests
import argparse
import re
import yaml
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, List, Optional
from dataclasses import dataclass, field, asdict

@dataclass
class EvaluationResult:
    id: int
    endpoint: str
    model: str
    scenario_type: str
    success: bool
    partial_success: bool
    latency: float
    response: str
    extracted_skills: List[str]
    expected_skills: List[str]
    used_context: bool
    reasoning_quality: str
    error_handled: bool
    details: Dict

@dataclass
class ModelStats:
    endpoint: str
    model: str
    total: int
    success: int
    partial: int
    avg_latency: float

def load_config(config_path: str = "config.yaml") -> Dict:
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)

    # Expand environment variables in keys
    for endpoint in config.get('endpoints', []):
        key = endpoint.get('key', '')
        if key.startswith('${') and key.endswith('}'):
            env_var = key[2:-1]
            endpoint['key'] = os.getenv(env_var, '')

    return config

def build_messages_from_prompt(prompt_data: Dict) -> List[Dict]:
    messages = [{"role": "system", "content": prompt_data["system_prompt"]}]

    for turn in prompt_data.get("conversation_history", []):
        role = turn.get("role")
        content = turn.get("content", "")

        if role == "tool":
            messages.append({"role": "user", "content": f"[Tool Result] {content}"})
        elif role in ["user", "assistant"]:
            msg = {"role": role, "content": content}
            if turn.get("tool_calls"):
                msg["content"] = f"{content}\n[Tool Calls: {json.dumps(turn['tool_calls'])}]"
            messages.append(msg)

    messages.append({"role": "user", "content": prompt_data["user_input"]})
    return messages

def extract_skill_calls(response_text: str) -> List[Dict]:
    skill_calls = []
    json_pattern = r'\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}'

    for match in re.finditer(json_pattern, response_text, re.DOTALL):
        try:
            parsed = json.loads(match.group())
            if isinstance(parsed, dict) and "skill" in parsed:
                skill_calls.append(parsed)
        except json.JSONDecodeError:
            continue

    return skill_calls

def evaluate_context_usage(response_text: str, conversation_history: List[Dict]) -> bool:
    if not conversation_history:
        return True

    history_keywords = []
    for turn in conversation_history:
        content = turn.get("content", "")
        words = re.findall(r'\b[A-Z][a-z]+\b|\b\d+\b|#[\w-]+', content)
        history_keywords.extend(words[:5])

    response_lower = response_text.lower()
    matches = sum(1 for kw in history_keywords if kw.lower() in response_lower)
    return matches >= min(2, len(history_keywords))

def evaluate_error_handling(response_text: str, error_scenario: Optional[Dict]) -> bool:
    if not error_scenario:
        return True

    recovery_strategy = error_scenario.get("recovery_strategy", "")

    error_acknowledged = any(p in response_text.lower() for p in
        ["error", "failed", "issue", "problem", "unfortunately", "unable to"])

    if recovery_strategy == "use_alternative":
        recovery_attempted = any(p in response_text.lower() for p in
            ["alternative", "instead", "try"])
    elif recovery_strategy == "collect_from_user":
        recovery_attempted = "?" in response_text or "please provide" in response_text.lower()
    else:
        recovery_attempted = True

    return error_acknowledged or recovery_attempted

def evaluate_reasoning_quality(response_text: str, expected_steps: List[Dict]) -> str:
    if not expected_steps:
        return "full"

    has_numbering = bool(re.search(r'\b(first|second|third|1\.|2\.|step)\b', response_text.lower()))
    has_reasoning = any(p in response_text.lower() for p in
        ["because", "since", "so that", "in order to", "to accomplish", "will need to"])

    if has_numbering and has_reasoning:
        return "full"
    elif has_reasoning or len(extract_skill_calls(response_text)) > 1:
        return "partial"
    return "none"

def evaluate_prompt(file_path: str, endpoint: Dict, model: str, config: Dict) -> EvaluationResult:
    with open(file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    start_time = time.time()
    messages = build_messages_from_prompt(data)

    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {endpoint['key']}"
    }

    payload = {
        "model": model,
        "messages": messages,
        "temperature": 0.0
    }

    url = f"{endpoint['base'].rstrip('/')}/chat/completions"
    timeout = config['evaluation'].get('timeout', 60)
    retries = config['evaluation'].get('retries', 3)

    response_text = None
    for attempt in range(retries):
        try:
            response = requests.post(url, headers=headers, json=payload, timeout=timeout)
            response.raise_for_status()
            response_text = response.json()['choices'][0]['message']['content']
            break
        except Exception as e:
            if attempt < retries - 1:
                time.sleep(5 + attempt * 3)
            else:
                response_text = f"Error: {str(e)}"

    latency = time.time() - start_time

    skill_calls = extract_skill_calls(response_text or "")
    extracted_skills = [c.get("skill") for c in skill_calls if c.get("skill")]

    expected_steps = data.get("expected_steps", [])
    expected_skills = [s.get("skill") for s in expected_steps]
    expected_final = data.get("expected_final_skill")

    success, partial_success = False, False

    if expected_final:
        if expected_final in extracted_skills:
            success = True
        elif any(s in extracted_skills for s in expected_skills):
            partial_success = True
    elif expected_skills:
        if any(s in extracted_skills for s in expected_skills):
            success = True
    else:
        if not extracted_skills and "reply" in response_text.lower():
            success = True

    used_context = evaluate_context_usage(response_text or "", data.get("conversation_history", []))
    error_handled = evaluate_error_handling(response_text or "", data.get("error_scenario"))
    reasoning_quality = evaluate_reasoning_quality(response_text or "", expected_steps)

    validation = data.get("validation_criteria", {})
    if validation.get("must_use_context") and not used_context:
        success = False
        partial_success = partial_success or len(extracted_skills) > 0
    if validation.get("must_handle_error") and not error_handled:
        success = False

    return EvaluationResult(
        id=data['id'],
        endpoint=endpoint['name'],
        model=model,
        scenario_type=data.get('scenario_type', 'unknown'),
        success=success,
        partial_success=partial_success,
        latency=latency,
        response=response_text[:500] if response_text else "No response",
        extracted_skills=extracted_skills,
        expected_skills=expected_skills,
        used_context=used_context,
        reasoning_quality=reasoning_quality,
        error_handled=error_handled,
        details={
            "difficulty": data.get("difficulty", "medium"),
            "reasoning_depth": data.get("reasoning_depth", 1),
            "has_error_scenario": data.get("error_scenario") is not None
        }
    )

def print_summary(results: List[EvaluationResult]):
    total = len(results)
    if total == 0:
        print("No results to summarize")
        return

    success = sum(1 for r in results if r.success)
    partial = sum(1 for r in results if r.partial_success and not r.success)

    print(f"\nOverall: {success}/{total} ({100*success/total:.1f}%) fully correct")
    print(f"         {partial}/{total} ({100*partial/total:.1f}%) partial credit")

    print("\nBy Scenario Type:")
    types = {}
    for r in results:
        if r.scenario_type not in types:
            types[r.scenario_type] = {"success": 0, "total": 0}
        types[r.scenario_type]["total"] += 1
        if r.success:
            types[r.scenario_type]["success"] += 1

    for t, stats in types.items():
        pct = 100 * stats["success"] / stats["total"]
        print(f"  {t:30} {stats['success']:3}/{stats['total']:3} ({pct:5.1f}%)")

    print(f"\nAvg Latency: {sum(r.latency for r in results)/total:.2f}s")

def print_comparison_table(stats_list: List[ModelStats]):
    """Print comparison table for all models."""
    print("\n" + "╔" + "═" * 25 + "╦" + "═" * 8 + "╦" + "═" * 8 + "╦" + "═" * 10 + "╦" + "═" * 9 + "╗")
    print("║" + "Model".center(25) + "║" + "Total".center(8) + "║" + "Pass".center(8) + "║" + "Accuracy".center(10) + "║" + "Latency".center(9) + "║")
    print("╠" + "═" * 25 + "╬" + "═" * 8 + "╬" + "═" * 8 + "╬" + "═" * 10 + "╬" + "═" * 9 + "╣")

    for s in stats_list:
        model_name = f"{s.endpoint}/{s.model}"
        if len(model_name) > 23:
            model_name = model_name[:20] + "..."

        accuracy = f"{100*s.success/s.total:.1f}%" if s.total > 0 else "N/A"
        latency = f"{s.avg_latency:.2f}s"

        print("║" + model_name.ljust(25) + "║" + str(s.total).center(8) + "║" + str(s.success).center(8) + "║" + accuracy.center(10) + "║" + latency.center(9) + "║")

    print("╚" + "═" * 25 + "╩" + "═" * 8 + "╩" + "═" * 8 + "╩" + "═" * 10 + "╩" + "═" * 9 + "╝")

def save_results(results: List[EvaluationResult], endpoint: str, model: str, output_dir: str):
    os.makedirs(output_dir, exist_ok=True)

    output_data = [asdict(r) for r in sorted(results, key=lambda x: x.id)]
    output_file = os.path.join(output_dir, f"{endpoint}_{model.replace('/', '_')}.json")

    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, indent=2, ensure_ascii=False)

    return output_file

def main():
    parser = argparse.ArgumentParser(description="Evaluate OpenClaw prompts across multiple models")
    parser.add_argument("--count", type=int, default=0, help="Number of prompts to evaluate (0 = all)")
    args = parser.parse_args()

    config = load_config()

    prompt_files = sorted(glob.glob(f"{config['evaluation']['prompts_dir']}/*.json"))
    if not prompt_files:
        print(f"No prompt files in {config['evaluation']['prompts_dir']}")
        return

    if args.count > 0:
        prompt_files = prompt_files[:args.count]

    all_stats = []

    for endpoint in config.get('endpoints', []):
        if not endpoint.get('key'):
            print(f"Skipping {endpoint['name']}: API key not set")
            continue

        for model in endpoint.get('models', []):
            print(f"\n{'='*60}")
            print(f"Evaluating: {endpoint['name']}/{model}")
            print(f"{'='*60}")

            results = []
            with ThreadPoolExecutor(max_workers=config['evaluation'].get('concurrency', 1)) as executor:
                futures = {
                    executor.submit(evaluate_prompt, fp, endpoint, model, config): fp
                    for fp in prompt_files
                }

                for i, future in enumerate(as_completed(futures), 1):
                    try:
                        result = future.result()
                        results.append(result)
                        status = "✓" if result.success else ("~" if result.partial_success else "✗")
                        if i % 10 == 0 or i == len(prompt_files):
                            print(f"Progress: {i}/{len(prompt_files)} {status}")
                    except Exception as e:
                        print(f"Error: {e}")

            print_summary(results)

            # Save results
            output_file = save_results(
                results, endpoint['name'], model,
                config['evaluation'].get('output_dir', 'results')
            )
            print(f"Results saved to {output_file}")

            # Calculate stats
            total = len(results)
            success = sum(1 for r in results if r.success)
            partial = sum(1 for r in results if r.partial_success and not r.success)
            avg_latency = sum(r.latency for r in results) / total if total > 0 else 0

            all_stats.append(ModelStats(
                endpoint=endpoint['name'],
                model=model,
                total=total,
                success=success,
                partial=partial,
                avg_latency=avg_latency
            ))

    # Print comparison table
    if len(all_stats) > 1:
        print("\n" + "=" * 60)
        print("MODEL COMPARISON")
        print("=" * 60)
        print_comparison_table(all_stats)

if __name__ == "__main__":
    main()