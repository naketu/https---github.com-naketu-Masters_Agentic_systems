"""LLM-as-a-judge metrics for outputs produced by ``llm_run.ipynb``.

The notebook writes batch analyses to files like:

    models_kaggle/LLM_analysis/v2/openai_gpt-oss-20b/json/analytical_results.txt

Each JSON item has this shape:

    "[15, 13, 42, 29, 32]": [
        [analysis_run_0, analysis_run_1, analysis_run_2],
        {"1": "Monitoring 1 has ...", ...},
        monitoring_query,
        analyst_model
    ]

Older files where the first item is a single analysis string are also supported.

This script evaluates those analyses with an LLM judge and calculates:

- ``accuracy``: share of analysis batches where every planted monitoring
  problem was found;
- ``accuracy@3``: for the same monitoring batch evaluated 3 times, whether at
  least one of the 3 runs was fully correct;
- ``accuracy^3``: for the same monitoring batch evaluated 3 times, whether all
  3 runs were fully correct;
- ``fraction_found`` for every batch and every monitoring run.

Examples:

    # Judge notebook outputs with local Ollama.
    .venv/bin/python models_kaggle/evaluate_llm_run_metrics.py \
        --input models_kaggle/LLM_analysis/v2/openai_gpt-oss-20b/json/analytical_results.txt \
        --judge-provider ollama \
        --judge-model qwen3.5:9b

    # Judge through a VseLLM/OpenAI-compatible endpoint.
    # Set VSELLM_API_KEY first.
    .venv/bin/python models_kaggle/evaluate_llm_run_metrics.py \
        --input models_kaggle/LLM_analysis/v2/openai_gpt-oss-20b/json/analytical_results.txt \
        --judge-provider openai-compatible \
        --judge-model openai/gpt-oss-20b

    # Recalculate metrics from a previous judge output without new LLM calls.
    .venv/bin/python models_kaggle/evaluate_llm_run_metrics.py \
        --from-judged models_kaggle/LLM_analysis/evaluation/llm_run_judged_metrics.json

    # Three repeated runs can be passed as three inputs with the same batch keys.
    .venv/bin/python models_kaggle/evaluate_llm_run_metrics.py \
        --input run_0/analytical_results.txt \
        --input run_1/analytical_results.txt \
        --input run_2/analytical_results.txt
"""

from __future__ import annotations

import argparse
import ast
import concurrent.futures
import json
import os
import re
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import requests
from pydantic import BaseModel, ValidationError


DEFAULT_INPUT = "models_kaggle/LLM_analysis/v2/openai_gpt-oss-20b/json/analytical_results.txt"
DEFAULT_OUTPUT = "models_kaggle/LLM_analysis/evaluation/llm_run_judged_metrics.json"


JUDGE_PROMPT = """
You are a strict LLM-as-a-judge evaluator for ML monitoring analysis.

You are given:
1) several ground-truth monitoring problems from llm_run.ipynb;
2) one analysis written by an analytics LLM.

For each ground-truth monitoring problem, decide whether the analysis found it.
Give credit only when the analysis identifies the same affected feature or
metric and roughly the same corruption/failure mode. Do not give credit for a
generic drift claim when the concrete feature or mechanism is wrong. Exact
wording and exact numeric values are not required.

Return only valid JSON matching the schema.
""".strip()


class MonitoringJudgeResult(BaseModel):
    monitoring_position: int
    monitoring_id: int | None = None
    true_problem: str
    found: bool
    rationale: str = ""


class LlmRunJudgeOutput(BaseModel):
    analysis_fully_correct: bool
    number_of_true_problems: int
    number_of_problems_found_by_analytics: int
    monitoring_results: list[MonitoringJudgeResult]
    comments: str = ""


@dataclass(frozen=True)
class LlmRunTask:
    batch_key: str
    monitoring_ids: list[int]
    analysis: str
    true_problems: list[dict[str, Any]]
    monitoring_query: str
    analyst_model: str | None


@dataclass(frozen=True)
class LlmRunRecord:
    batch_key: str
    monitoring_ids: list[int]
    analyst_model: str | None
    judge_provider: str
    judge_model: str | None
    number_of_true_problems: int
    number_of_problems_found_by_analytics: int
    analysis_fully_correct: bool
    fraction_found: float
    judge: dict[str, Any]


def read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(value, file, ensure_ascii=False, indent=2)
        file.write("\n")


def parse_monitoring_ids(batch_key: str) -> list[int]:
    try:
        parsed = ast.literal_eval(batch_key)
    except (SyntaxError, ValueError) as error:
        raise ValueError(f"Cannot parse monitoring ids from key {batch_key!r}.") from error
    if not isinstance(parsed, list):
        raise ValueError(f"Expected list-like monitoring ids in key {batch_key!r}.")
    return [int(item) for item in parsed]


def monitoring_position_from_truth_key(raw_key: str) -> int:
    match = re.search(r"\d+", str(raw_key))
    if not match:
        raise ValueError(f"Cannot parse monitoring position from truth key {raw_key!r}.")
    return int(match.group(0))


def load_llm_run_tasks(input_path: Path) -> list[LlmRunTask]:
    data = read_json(input_path)
    if not isinstance(data, dict):
        raise ValueError(f"Expected a JSON object in {input_path}.")

    tasks: list[LlmRunTask] = []
    for batch_key, value in data.items():
        if not isinstance(value, list) or len(value) < 3:
            raise ValueError(f"Unexpected analytical result shape for key {batch_key!r}.")

        monitoring_ids = parse_monitoring_ids(batch_key)
        raw_analyses = value[0]
        analyses = raw_analyses if isinstance(raw_analyses, list) else [raw_analyses]
        truth_dict = value[1]
        monitoring_query = str(value[2])
        analyst_model = str(value[3]) if len(value) > 3 else None

        if not isinstance(truth_dict, dict):
            raise ValueError(f"Expected truth dict for key {batch_key!r}.")

        true_problems = []
        for raw_position, problem in sorted(
            truth_dict.items(),
            key=lambda item: monitoring_position_from_truth_key(item[0]),
        ):
            position = monitoring_position_from_truth_key(raw_position)
            monitoring_id = monitoring_ids[position - 1] if position <= len(monitoring_ids) else None
            true_problems.append(
                {
                    "monitoring_position": position,
                    "monitoring_id": monitoring_id,
                    "true_problem": str(problem),
                }
            )

        for analysis in analyses:
            tasks.append(
                LlmRunTask(
                    batch_key=batch_key,
                    monitoring_ids=monitoring_ids,
                    analysis=str(analysis),
                    true_problems=true_problems,
                    monitoring_query=monitoring_query,
                    analyst_model=analyst_model,
                )
            )

    return tasks


def judge_query(task: LlmRunTask) -> str:
    truth_json = json.dumps(task.true_problems, ensure_ascii=False, indent=2)
    return (
        f"Ground truth monitoring problems:\n{truth_json}\n\n"
        f"Analytics LLM analysis:\n{task.analysis}\n\n"
        "Judge every monitoring problem independently. The monitoring_position "
        "refers to the Monitoring N label inside the analysis prompt."
    )


def strip_thinking(content: str) -> str:
    if "</think>" in content:
        content = content.split("</think>", 1)[1].strip()
    return content.strip()


def extract_json_object(content: str) -> str:
    content = strip_thinking(content)
    if content.startswith("{") and content.endswith("}"):
        return content
    start = content.find("{")
    end = content.rfind("}")
    if start >= 0 and end > start:
        return content[start : end + 1]
    return content


def call_ollama_judge(
    query: str,
    model: str,
    url: str,
    timeout: int,
) -> LlmRunJudgeOutput:
    payload = {
        "model": model,
        "messages": [
            {
                "role": "system",
                "content": JUDGE_PROMPT
                + "\n\nReturn only valid JSON matching this schema:\n"
                + json.dumps(LlmRunJudgeOutput.model_json_schema(), ensure_ascii=False),
            },
            {"role": "user", "content": query},
        ],
        "stream": False,
        "format": LlmRunJudgeOutput.model_json_schema(),
    }
    response = requests.post(url, json=payload, timeout=timeout)
    response.raise_for_status()
    content = response.json()["message"]["content"]
    return LlmRunJudgeOutput.model_validate_json(extract_json_object(content))


def call_openai_compatible_judge(
    query: str,
    model: str,
    base_url: str,
    api_key: str,
    timeout: int,
) -> LlmRunJudgeOutput:
    payload = {
        "model": model,
        "messages": [
            {
                "role": "system",
                "content": JUDGE_PROMPT
                + "\n\nReturn only valid JSON matching this schema:\n"
                + json.dumps(LlmRunJudgeOutput.model_json_schema(), ensure_ascii=False),
            },
            {"role": "user", "content": query},
        ],
        "stream": False,
        "response_format": {"type": "json_object"},
    }
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    response = requests.post(base_url, json=payload, headers=headers, timeout=timeout)
    if response.status_code >= 400:
        payload.pop("response_format", None)
        response = requests.post(base_url, json=payload, headers=headers, timeout=timeout)
    response.raise_for_status()
    content = response.json()["choices"][0]["message"]["content"]
    return LlmRunJudgeOutput.model_validate_json(extract_json_object(content))


def run_judge(
    task: LlmRunTask,
    provider: Literal["ollama", "openai-compatible"],
    model: str,
    timeout: int,
    ollama_url: str,
    openai_base_url: str,
    api_key_env: str,
) -> LlmRunJudgeOutput:
    query = judge_query(task)
    if provider == "ollama":
        return call_ollama_judge(query, model, ollama_url, timeout)

    api_key = os.getenv(api_key_env)
    if not api_key:
        raise ValueError(f"{api_key_env} is not set.")
    return call_openai_compatible_judge(query, model, openai_base_url, api_key, timeout)


def align_judge_with_truth(task: LlmRunTask, judge: LlmRunJudgeOutput) -> dict[str, Any]:
    """Normalize judge output and recompute counts from per-monitoring decisions."""

    by_position = {item.monitoring_position: item for item in judge.monitoring_results}
    monitoring_results: list[dict[str, Any]] = []

    for truth in task.true_problems:
        position = int(truth["monitoring_position"])
        judged = by_position.get(position)
        found = bool(judged.found) if judged else False
        rationale = judged.rationale if judged else "Judge did not return this monitoring position."
        monitoring_results.append(
            {
                "monitoring_position": position,
                "monitoring_id": truth["monitoring_id"],
                "true_problem": truth["true_problem"],
                "found": found,
                "rationale": rationale,
            }
        )

    true_count = len(monitoring_results)
    found_count = sum(1 for item in monitoring_results if item["found"])
    return {
        "analysis_fully_correct": true_count > 0 and found_count == true_count,
        "number_of_true_problems": true_count,
        "number_of_problems_found_by_analytics": found_count,
        "monitoring_results": monitoring_results,
        "comments": judge.comments,
    }


def record_from_judge(
    task: LlmRunTask,
    judge: LlmRunJudgeOutput,
    judge_provider: str,
    judge_model: str | None,
) -> LlmRunRecord:
    normalized_judge = align_judge_with_truth(task, judge)
    true_count = normalized_judge["number_of_true_problems"]
    found_count = normalized_judge["number_of_problems_found_by_analytics"]
    fraction_found = found_count / true_count if true_count else 0.0
    return LlmRunRecord(
        batch_key=task.batch_key,
        monitoring_ids=task.monitoring_ids,
        analyst_model=task.analyst_model,
        judge_provider=judge_provider,
        judge_model=judge_model,
        number_of_true_problems=true_count,
        number_of_problems_found_by_analytics=found_count,
        analysis_fully_correct=normalized_judge["analysis_fully_correct"],
        fraction_found=fraction_found,
        judge=normalized_judge,
    )


def current_judge_payload(
    records: list[LlmRunRecord],
    k: int,
    errors: list[dict[str, Any]] | None = None,
    status: str = "running",
    total_tasks: int | None = None,
) -> dict[str, Any]:
    return {
        "status": status,
        "progress": {
            "completed": len(records),
            "failed": len(errors or []),
            "total": total_tasks,
        },
        "metrics": calculate_metrics(records, k=k),
        "records": [asdict(record) for record in records],
        "errors": errors or [],
    }


def write_judge_checkpoint(
    output_path: Path | str | None,
    records: list[LlmRunRecord],
    k: int,
    errors: list[dict[str, Any]] | None = None,
    status: str = "running",
    total_tasks: int | None = None,
) -> None:
    if output_path is None:
        return
    write_json(
        Path(output_path),
        current_judge_payload(
            records=records,
            k=k,
            errors=errors,
            status=status,
            total_tasks=total_tasks,
        ),
    )


def judge_tasks(
    tasks: list[LlmRunTask],
    provider: Literal["ollama", "openai-compatible"],
    model: str,
    timeout: int,
    ollama_url: str,
    openai_base_url: str,
    api_key_env: str,
    max_workers: int = 1,
    checkpoint_path: Path | str | None = None,
    checkpoint_k: int = 3,
) -> list[LlmRunRecord]:
    if not tasks:
        write_judge_checkpoint(
            checkpoint_path,
            records=[],
            k=checkpoint_k,
            status="completed",
            total_tasks=0,
        )
        return []

    max_workers = max(1, min(max_workers, len(tasks)))
    records_by_index: list[LlmRunRecord | None] = [None] * len(tasks)
    errors: list[dict[str, Any]] = []
    print(
        f"judging {len(tasks)} analysis runs with max_workers={max_workers}",
        file=sys.stderr,
    )

    def completed_records() -> list[LlmRunRecord]:
        return [record for record in records_by_index if record is not None]

    def judge_one(index: int, task: LlmRunTask) -> tuple[int, LlmRunRecord, float]:
        start = time.time()
        try:
            judge = run_judge(
                task,
                provider=provider,
                model=model,
                timeout=timeout,
                ollama_url=ollama_url,
                openai_base_url=openai_base_url,
                api_key_env=api_key_env,
            )
        except (requests.RequestException, ValidationError, ValueError) as error:
            raise RuntimeError(f"Judge failed for batch {task.batch_key}: {error}") from error
        duration = time.time() - start
        return index, record_from_judge(task, judge, provider, model), duration

    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(judge_one, index, task): (index, task)
            for index, task in enumerate(tasks)
        }

        for completed, future in enumerate(concurrent.futures.as_completed(futures), start=1):
            index, task = futures[future]
            try:
                result_index, record, duration = future.result()
            except Exception as error:
                errors.append(
                    {
                        "task_index": index,
                        "batch_key": task.batch_key,
                        "monitoring_ids": task.monitoring_ids,
                        "error_type": type(error).__name__,
                        "error": str(error),
                    }
                )
                write_judge_checkpoint(
                    checkpoint_path,
                    records=completed_records(),
                    k=checkpoint_k,
                    errors=errors,
                    status="running",
                    total_tasks=len(tasks),
                )
                print(
                    f"[{completed}/{len(tasks)}] failed batch {task.batch_key}: {error}",
                    file=sys.stderr,
                )
                continue

            records_by_index[result_index] = record
            records = completed_records()
            write_judge_checkpoint(
                checkpoint_path,
                records=records,
                k=checkpoint_k,
                errors=errors,
                status="running",
                total_tasks=len(tasks),
            )
            print(
                f"[{completed}/{len(tasks)}] judged batch {task.batch_key} in {duration:.1f}s; "
                f"saved {len(records)} records",
                file=sys.stderr,
            )

    records = completed_records()
    final_status = "failed" if errors else "completed"
    write_judge_checkpoint(
        checkpoint_path,
        records=records,
        k=checkpoint_k,
        errors=errors,
        status=final_status,
        total_tasks=len(tasks),
    )

    if errors:
        first_error = errors[0]
        raise RuntimeError(
            f"Judge failed for {len(errors)} of {len(tasks)} analysis runs. "
            f"Saved {len(records)} successful records to {checkpoint_path}. "
            f"First failure: batch {first_error['batch_key']}: {first_error['error']}"
        )

    return records


def mean(values: list[float]) -> float | None:
    if not values:
        return None
    return sum(values) / len(values)


def group_records_by_batch(records: list[LlmRunRecord]) -> dict[str, list[LlmRunRecord]]:
    grouped: dict[str, list[LlmRunRecord]] = {}
    for record in records:
        grouped.setdefault(record.batch_key, []).append(record)
    return grouped


def calculate_metrics(records: list[LlmRunRecord], k: int = 3) -> dict[str, Any]:
    if not records:
        return {
            "n_batches": 0,
            "n_monitoring_runs": 0,
            "accuracy": None,
            f"accuracy_at_{k}": None,
            f"accuracy_pow_{k}": None,
            "mean_fraction_found": None,
            "micro_fraction_found": None,
            "batches": [],
            "monitoring_runs": [],
        }

    grouped_records = group_records_by_batch(records)
    batch_accuracy_flags = [float(record.analysis_fully_correct) for record in records]
    accuracy = mean(batch_accuracy_flags)
    total_found = sum(record.number_of_problems_found_by_analytics for record in records)
    total_true = sum(record.number_of_true_problems for record in records)

    run_rows = []
    repeat_groups = []
    monitoring_runs = []
    accuracy_at_k_flags: list[float] = []
    accuracy_pow_k_flags: list[float] = []
    incomplete_repeat_groups = 0

    for batch_key, group in grouped_records.items():
        first_k = group[:k]
        first_k_flags = [record.analysis_fully_correct for record in first_k]
        has_full_k_runs = len(first_k) == k
        if has_full_k_runs:
            accuracy_at_k_flags.append(float(any(first_k_flags)))
            accuracy_pow_k_flags.append(float(all(first_k_flags)))
        else:
            incomplete_repeat_groups += 1

        repeat_groups.append(
            {
                "batch_key": batch_key,
                "monitoring_ids": group[0].monitoring_ids,
                "n_runs": len(group),
                f"first_{k}_runs_available": len(first_k),
                f"accuracy_at_{k}_hit": any(first_k_flags) if has_full_k_runs else None,
                f"accuracy_pow_{k}_hit": all(first_k_flags) if has_full_k_runs else None,
                "run_flags": first_k_flags,
            }
        )

        for run_index, record in enumerate(group):
            run_rows.append(
                {
                    "batch_key": record.batch_key,
                    "run_index": run_index,
                    "monitoring_ids": record.monitoring_ids,
                    "analyst_model": record.analyst_model,
                    "found": record.number_of_problems_found_by_analytics,
                    "true": record.number_of_true_problems,
                    "fraction_found": record.fraction_found,
                    "analysis_fully_correct": record.analysis_fully_correct,
                }
            )

            for item in record.judge["monitoring_results"]:
                monitoring_runs.append(
                    {
                        "batch_key": record.batch_key,
                        "run_index": run_index,
                        "monitoring_position": item["monitoring_position"],
                        "monitoring_id": item["monitoring_id"],
                        "true_problem": item["true_problem"],
                        "found": item["found"],
                        "fraction_found": 1.0 if item["found"] else 0.0,
                        "rationale": item["rationale"],
                    }
                )

    metrics = {
        "definitions": {
            "accuracy": "Share of individual llm_run analysis runs where every planted monitoring problem was found.",
            f"accuracy_at_{k}": (
                f"For each monitoring batch with at least {k} judged repeated runs, "
                f"1 if at least one of the first {k} runs was fully correct; then averaged."
            ),
            f"accuracy_pow_{k}": (
                f"For each monitoring batch with at least {k} judged repeated runs, "
                f"1 if all of the first {k} runs were fully correct; then averaged."
            ),
            "mean_fraction_found": "Mean per-batch found_true_problems / true_problems.",
            "micro_fraction_found": "Sum(found_true_problems) / sum(true_problems).",
            "monitoring_runs.fraction_found": "Per individual monitoring problem: 1 if found, else 0.",
        },
        "n_batches": len(grouped_records),
        "n_analysis_runs": len(records),
        "n_monitoring_runs": len(monitoring_runs),
        "n_repeat_groups_with_at_least_k_runs": len(accuracy_at_k_flags),
        "n_repeat_groups_with_less_than_k_runs": incomplete_repeat_groups,
        "k": k,
        "accuracy": accuracy,
        f"accuracy_at_{k}": mean(accuracy_at_k_flags),
        f"accuracy_pow_{k}": mean(accuracy_pow_k_flags),
        "mean_fraction_found": mean([record.fraction_found for record in records]),
        "micro_fraction_found": None if total_true == 0 else total_found / total_true,
        "total_found_true_problems": total_found,
        "total_true_problems": total_true,
        "repeat_groups": repeat_groups,
        "runs": run_rows,
        "monitoring_runs": monitoring_runs,
    }
    if k == 3:
        metrics["accuracy_pow_3"] = metrics[f"accuracy_pow_{k}"]
    return metrics


def load_records_from_judged(path: Path) -> list[LlmRunRecord]:
    payload = read_json(path)
    raw_records = payload.get("records", payload)
    if not isinstance(raw_records, list):
        raise ValueError(f"Could not find records list in {path}.")
    return [LlmRunRecord(**record) for record in raw_records]


def format_metric(value: float | None) -> str:
    if value is None:
        return "n/a"
    return f"{value:.4f}"


def compact_summary(metrics: dict[str, Any]) -> str:
    k = metrics.get("k", 3)
    return "\n".join(
        [
            f"batches: {metrics['n_batches']}",
            f"analysis runs: {metrics['n_analysis_runs']}",
            f"monitoring runs: {metrics['n_monitoring_runs']}",
            f"accuracy: {format_metric(metrics.get('accuracy'))}",
            f"accuracy@{k}: {format_metric(metrics.get(f'accuracy_at_{k}'))}",
            f"accuracy^{k}: {format_metric(metrics.get(f'accuracy_pow_{k}'))}",
            f"mean fraction found: {format_metric(metrics.get('mean_fraction_found'))}",
            f"micro fraction found: {format_metric(metrics.get('micro_fraction_found'))}",
            f"repeat groups with <{k} runs: {metrics['n_repeat_groups_with_less_than_k_runs']}",
        ]
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Judge llm_run.ipynb analytical_results.txt and calculate metrics."
    )
    parser.add_argument(
        "--input",
        action="append",
        help=(
            "Path to llm_run analytical_results.txt. Pass this three times for "
            "three repeated runs with the same batch keys. Defaults to the current "
            "v2 openai_gpt-oss-20b JSON output."
        ),
    )
    parser.add_argument(
        "--from-judged",
        default=None,
        help="Recalculate metrics from a previous output JSON instead of calling a judge.",
    )
    parser.add_argument("--output", default=DEFAULT_OUTPUT, help="Where to write judged records and metrics.")
    parser.add_argument("--judge-provider", choices=["ollama", "openai-compatible"], default="ollama")
    parser.add_argument("--judge-model", default="qwen3.5:9b")
    parser.add_argument("--ollama-url", default="http://localhost:11434/api/chat")
    parser.add_argument("--openai-base-url", default="https://api.vsellm.ru/v1/chat/completions")
    parser.add_argument("--api-key-env", default="VSELLM_API_KEY")
    parser.add_argument("--timeout", type=int, default=600)
    parser.add_argument(
        "--max-parallel-judge-requests",
        type=int,
        default=1,
        help="Maximum number of concurrent judge LLM requests.",
    )
    parser.add_argument("--k", type=int, default=3, help="k for accuracy@k.")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Only parse input and show how many batches/monitoring problems would be judged.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.from_judged:
        records = load_records_from_judged(Path(args.from_judged))
    else:
        input_paths = args.input or [DEFAULT_INPUT]
        tasks = []
        for input_path in input_paths:
            tasks.extend(load_llm_run_tasks(Path(input_path)))
        if args.dry_run:
            n_problems = sum(len(task.true_problems) for task in tasks)
            unique_batches = len({task.batch_key for task in tasks})
            print(f"parsed analysis runs: {len(tasks)}")
            print(f"unique monitoring batches: {unique_batches}")
            print(f"parsed monitoring problems: {n_problems}")
            print(f"inputs: {input_paths}")
            return
        records = judge_tasks(
            tasks,
            provider=args.judge_provider,
            model=args.judge_model,
            timeout=args.timeout,
            ollama_url=args.ollama_url,
            openai_base_url=args.openai_base_url,
            api_key_env=args.api_key_env,
            max_workers=args.max_parallel_judge_requests,
            checkpoint_path=Path(args.output),
            checkpoint_k=args.k,
        )

    payload = current_judge_payload(
        records=records,
        k=args.k,
        status="completed",
        total_tasks=len(records),
    )
    write_json(Path(args.output), payload)
    print(compact_summary(payload["metrics"]))
    print(f"\nwrote: {args.output}")


if __name__ == "__main__":
    main()
