"""Agentic LLM structures for ML monitoring analysis.

The classes here are intentionally small wrappers around an ``llm_request``
function with the same signature as the one used in ``final_pipeline.ipynb``:

    llm_request(prompt: str, query: str, judge: bool = False) -> str | LlmJudgeOutput

You can either pass your notebook function into each class or use the included
default Ollama implementation.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Literal, Sequence

from pydantic import BaseModel


AGENT_PROMPT = """
You are a business analyst expert in ML. You are going to recieve monitoring results from an ML system.
Analyze the ML model's feature distributions and test results, performance metrics (accuracy, precision, recall, F1, AUC-ROC), and data quality. Identify anomalies such as: performance drops between training/test sets, class imbalance issues, data leakage signs, or outliers in feature distributions. Flag discrepancies and
suggest root causes.

Be extremely careful with your analysis. You should analyse all monitoring results one by one and highlight all anomalies.
""".strip()


LLM_JUDGE_PROMPT = """
You are a head of ML department. You are given:
1) a 100% accurate fact about an accident that happend in the MLOPS pipeline.
2) an analysis from an analytics team.

Determine if the analysis of the team is correct. If multiple incidents occured, count how many of them were found by the analytics team.

analysis_fully_correct - true only if analytics team found all true problems
number_of_true_problems - number of true problems (from 100% accurate analysis)
number_of_problems_found_by_analytics - how many problems were found by analytics team
""".strip()


class LlmJudgeOutput(BaseModel):
    analysis_fully_correct: bool
    number_of_true_problems: int
    number_of_problems_found_by_analytics: int
    comments: str


class VerificationQuestions(BaseModel):
    questions: list[str]


LlmRequest = Callable[[str, str, bool], str | LlmJudgeOutput]

def default_llm_request(
    prompt: str,
    query: str,
    judge: bool = False,
    model: str = "qwen3:8b",
    url: str = "http://localhost:11434/api/chat",
    timeout: int = 600,
) -> str | LlmJudgeOutput:
    """Ollama chat request compatible with the user's notebook code."""

    import requests

    start_time = time.time()
    json_request: dict[str, Any] = {
        "model": model,
        "messages": [
            {
                "role": "system",
                "content": prompt + "\n\nReturn only valid JSON matching this schema." if judge else prompt,
            },
            {"role": "user", "content": query},
        ],
        "stream": False,
    }

    if judge:
        json_request["format"] = LlmJudgeOutput.model_json_schema()

    response = requests.post(url, json=json_request, timeout=timeout)
    response.raise_for_status()
    data = response.json()
    content = data["message"]["content"].strip()

    finish_time = time.time()
    print(f"LLM request took {(finish_time - start_time):.4f} seconds.")

    if "</think>" in content:
        content = content.split("</think>", 1)[1].strip()

    if judge:
        return LlmJudgeOutput.model_validate_json(content)
    return content


@dataclass
class AgentRunResult:
    structure: str
    analysis: str
    intermediate_steps: list[str] = field(default_factory=list)
    judge: LlmJudgeOutput | None = None


def load_monitoring_json(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as file:
        return json.load(file)


def monitoring_to_query(monitoring_result: str | dict[str, Any] | list[Any]) -> str:
    if isinstance(monitoring_result, str):
        return monitoring_result
    return json.dumps(monitoring_result, ensure_ascii=False, indent=2)


def transform_monitoring_format(
    monitoring_result: str | dict[str, Any] | list[Any],
    output_format: str,
) -> str:
    """Convert monitoring output into a prompt-friendly text format.

    Supported formats:
    - ``json``: pretty JSON.
    - ``md_kv``: Markdown key-value blocks.
    - ``html``: nested HTML lists/tables.
    - ``df``: pandas DataFrame string representation, one table per top-level list.
    """

    if isinstance(monitoring_result, str):
        try:
            parsed: Any = json.loads(monitoring_result)
        except json.JSONDecodeError:
            parsed = monitoring_result
    else:
        parsed = monitoring_result

    if output_format == "json":
        return json.dumps(parsed, ensure_ascii=False, indent=2)
    if output_format == "md_kv":
        return _to_markdown_kv(parsed)
    if output_format == "html":
        return _to_html(parsed)
    if output_format == "df":
        return _to_dataframe_string(parsed)
    raise ValueError(f"Unsupported monitoring format: {output_format}")


def _to_markdown_kv(value: Any, level: int = 1) -> str:
    lines: list[str] = []

    if isinstance(value, dict):
        for key, item in value.items():
            if isinstance(item, (dict, list)):
                lines.append(f"{'#' * min(level, 6)} {key}")
                lines.append(_to_markdown_kv(item, level + 1))
            else:
                lines.append(f"- **{key}**: {_scalar_to_text(item)}")
        return "\n".join(line for line in lines if line != "")

    if isinstance(value, list):
        for index, item in enumerate(value, start=1):
            if isinstance(item, (dict, list)):
                lines.append(f"{'#' * min(level, 6)} Item {index}")
                lines.append(_to_markdown_kv(item, level + 1))
            else:
                lines.append(f"- {_scalar_to_text(item)}")
        return "\n".join(line for line in lines if line != "")

    return _scalar_to_text(value)


def _to_html(value: Any) -> str:
    import html

    if isinstance(value, dict):
        rows = []
        for key, item in value.items():
            rows.append(
                "<tr>"
                f"<th>{html.escape(str(key))}</th>"
                f"<td>{_to_html(item)}</td>"
                "</tr>"
            )
        return "<table>\n" + "\n".join(rows) + "\n</table>"

    if isinstance(value, list):
        if all(isinstance(item, dict) for item in value):
            keys = _ordered_keys(value)
            header = "".join(f"<th>{html.escape(str(key))}</th>" for key in keys)
            rows = [f"<tr>{header}</tr>"]
            for item in value:
                cells = "".join(f"<td>{_to_html(item.get(key, ''))}</td>" for key in keys)
                rows.append(f"<tr>{cells}</tr>")
            return "<table>\n" + "\n".join(rows) + "\n</table>"
        items = "\n".join(f"<li>{_to_html(item)}</li>" for item in value)
        return f"<ul>\n{items}\n</ul>"

    return html.escape(_scalar_to_text(value))


def _to_dataframe_string(value: Any) -> str:
    import pandas as pd

    if isinstance(value, list):
        for value_ in value:
            for k in value_.keys():
                if isinstance(value_[k], dict):
                    value_[k] = str(value_[k])

    tables: list[str] = []

    if isinstance(value, dict):
        for key, item in value.items():
            if isinstance(item, list):
                tables.append(f"[{key}]")
                tables.append(pd.json_normalize(item).to_string(index=False))
            elif isinstance(item, dict):
                tables.append(f"[{key}]")
                tables.append(pd.json_normalize(item).to_string(index=False))
            else:
                tables.append(f"{key}: {_scalar_to_text(item)}")
        return "\n\n".join(tables)

    if isinstance(value, list):
        return pd.json_normalize(value).to_string(index=False)

    return pd.DataFrame({"value": [value]}).to_string(index=False)


def _ordered_keys(items: Sequence[dict[str, Any]]) -> list[str]:
    keys: list[str] = []
    for item in items:
        for key in item:
            if key not in keys:
                keys.append(key)
    return keys


def _scalar_to_text(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False)
    return str(value)


class MonitoringAgentBase:
    """Base class shared by all monitoring-agent structures."""

    structure_name = "Base"

    def __init__(
        self,
        llm_request: LlmRequest = default_llm_request,
        agent_prompt: str = AGENT_PROMPT,
        judge_prompt: str = LLM_JUDGE_PROMPT,
    ) -> None:
        self.llm_request = llm_request
        self.agent_prompt = agent_prompt
        self.judge_prompt = judge_prompt

    def run(
        self,
        monitoring_result: str | dict[str, Any] | list[Any],
        anomaly_explanation: str | None = None,
    ) -> AgentRunResult:
        raise NotImplementedError

    def judge(self, anomaly_explanation: str, analysis: str) -> LlmJudgeOutput:
        judge_query = (
            f"Existing anomaly: {anomaly_explanation}\n\n"
            f"Analytics results: {analysis}"
        )
        result = self.llm_request(self.judge_prompt, judge_query, True)
        if not isinstance(result, LlmJudgeOutput):
            raise TypeError("Judge request must return LlmJudgeOutput.")
        return result

    def _query(self, monitoring_result: str | dict[str, Any] | list[Any]) -> str:
        return monitoring_to_query(monitoring_result)

    def _with_optional_judge(
        self,
        result: AgentRunResult,
        anomaly_explanation: str | None,
    ) -> AgentRunResult:
        if anomaly_explanation:
            result.judge = self.judge(anomaly_explanation, result.analysis)
        return result

    def _call(self, prompt: str, query: str) -> str:
        result = self.llm_request(prompt, query, False)
        if not isinstance(result, str):
            raise TypeError("Analysis request must return a string.")
        return result


class ChainOfThoughtMonitoringAgent(MonitoringAgentBase):
    """CoT: one careful step-by-step monitoring analysis."""

    structure_name = "CoT"

    def run(
        self,
        monitoring_result: str | dict[str, Any] | list[Any],
        anomaly_explanation: str | None = None,
    ) -> AgentRunResult:
        prompt = f"""
{self.agent_prompt}

Use Chain-of-Thought style decomposition, but do not reveal private hidden reasoning.
Return a concise, evidence-based analysis with these sections:
1. Metrics checked
2. Anomalies found
3. Likely root causes
4. Final incident summary
""".strip()

        analysis = self._call(prompt, self._query(monitoring_result))
        return self._with_optional_judge(
            AgentRunResult(self.structure_name, analysis),
            anomaly_explanation,
        )


class TreeOfThoughtMonitoringAgent(MonitoringAgentBase):
    """ToT: generate several candidate analyses, then synthesize the best one."""

    structure_name = "ToT"

    def __init__(
        self,
        llm_request: LlmRequest = default_llm_request,
        agent_prompt: str = AGENT_PROMPT,
        judge_prompt: str = LLM_JUDGE_PROMPT,
        branches: int = 3,
    ) -> None:
        super().__init__(llm_request, agent_prompt, judge_prompt)
        self.branches = branches

    def run(
        self,
        monitoring_result: str | dict[str, Any] | list[Any],
        anomaly_explanation: str | None = None,
    ) -> AgentRunResult:
        query = self._query(monitoring_result)
        branches: list[str] = []

        for branch_number in range(1, self.branches + 1):
            prompt = f"""
{self.agent_prompt}

You are branch {branch_number} in a Tree-of-Thought analysis.
Use a distinct diagnostic angle and return only the final evidence-based analysis:
- performance metrics
- drift and feature distributions
- data quality
- leakage or target-related anomalies
- likely root cause
""".strip()
            branches.append(self._call(prompt, query))

        synthesis_prompt = f"""
{self.agent_prompt}

You are the final Tree-of-Thought evaluator. Compare the candidate analyses,
keep only claims supported by monitoring evidence, resolve contradictions, and
produce the strongest final incident analysis.
""".strip()
        synthesis_query = (
            f"Monitoring result:\n{query}\n\n"
            f"Candidate analyses:\n{json.dumps(branches, ensure_ascii=False, indent=2)}"
        )
        analysis = self._call(synthesis_prompt, synthesis_query)
        return self._with_optional_judge(
            AgentRunResult(self.structure_name, analysis, branches),
            anomaly_explanation,
        )


class ChainOfVerificationMonitoringAgent(MonitoringAgentBase):
    """CoV: draft analysis, verify it with questions, then revise."""

    structure_name = "CoV"

    def __init__(
        self,
        llm_request: LlmRequest = default_llm_request,
        agent_prompt: str = AGENT_PROMPT,
        judge_prompt: str = LLM_JUDGE_PROMPT,
        question_count: int = 5,
    ) -> None:
        super().__init__(llm_request, agent_prompt, judge_prompt)
        self.question_count = question_count

    def run(
        self,
        monitoring_result: str | dict[str, Any] | list[Any],
        anomaly_explanation: str | None = None,
    ) -> AgentRunResult:
        query = self._query(monitoring_result)

        draft_prompt = f"""
{self.agent_prompt}

First create a draft analysis. Include concrete metric names and values where
they matter. Return only the draft analysis.
""".strip()
        draft = self._call(draft_prompt, query)

        questions_prompt = f"""
You are verifying an ML monitoring analysis. Create exactly {self.question_count}
verification questions that would expose hallucinations, missed anomalies, or
unsupported root-cause claims.

Return only valid JSON matching this schema:
{{"questions": ["question 1", "question 2"]}}
""".strip()
        questions_raw = self._call(
            questions_prompt,
            f"Monitoring result:\n{query}\n\nDraft analysis:\n{draft}",
        )
        questions = VerificationQuestions.model_validate_json(questions_raw).questions

        answers: list[str] = []
        for question in questions:
            answer_prompt = f"""
{self.agent_prompt}

Answer the verification question using only the monitoring result. If the
monitoring result does not contain enough evidence, say that explicitly.
""".strip()
            answers.append(
                self._call(
                    answer_prompt,
                    f"Monitoring result:\n{query}\n\nQuestion:\n{question}",
                )
            )

        final_prompt = f"""
{self.agent_prompt}

Revise the draft analysis using the verification answers. Remove unsupported
claims, add missed anomalies, and produce the final incident analysis.
""".strip()
        final_query = (
            f"Monitoring result:\n{query}\n\n"
            f"Draft analysis:\n{draft}\n\n"
            f"Verification questions:\n{json.dumps(questions, ensure_ascii=False, indent=2)}\n\n"
            f"Verification answers:\n{json.dumps(answers, ensure_ascii=False, indent=2)}"
        )
        analysis = self._call(final_prompt, final_query)
        return self._with_optional_judge(
            AgentRunResult(self.structure_name, analysis, [draft, questions_raw, *answers]),
            anomaly_explanation,
        )


class ChainOfAgentsMonitoringAgent(MonitoringAgentBase):
    """CoA: specialist agents analyze separate views, then a lead agent merges."""

    structure_name = "CoA"

    def __init__(
        self,
        llm_request: LlmRequest = default_llm_request,
        agent_prompt: str = AGENT_PROMPT,
        judge_prompt: str = LLM_JUDGE_PROMPT,
        roles: Sequence[tuple[str, str]] | None = None,
    ) -> None:
        super().__init__(llm_request, agent_prompt, judge_prompt)
        self.roles = roles or (
            (
                "Performance analyst",
                "Focus on accuracy, precision, recall, F1, AUC-ROC, confusion-matrix style metrics, and train/test discrepancies.",
            ),
            (
                "Data quality analyst",
                "Focus on missing values, infinite values, out-of-range values, duplicates, constant columns, and type/category problems.",
            ),
            (
                "Drift analyst",
                "Focus on numerical and categorical feature drift, distribution changes, and class imbalance.",
            ),
            (
                "Root-cause analyst",
                "Focus on leakage signs, target-related anomalies, operational causes, and incident summary.",
            ),
        )

    def run(
        self,
        monitoring_result: str | dict[str, Any] | list[Any],
        anomaly_explanation: str | None = None,
    ) -> AgentRunResult:
        query = self._query(monitoring_result)
        specialist_reports: list[str] = []

        for role_name, role_instruction in self.roles:
            prompt = f"""
{self.agent_prompt}

You are the {role_name}.
{role_instruction}

Return only your specialist findings. Be precise and avoid claims unsupported by
the monitoring result.
""".strip()
            specialist_reports.append(self._call(prompt, query))

        lead_prompt = f"""
{self.agent_prompt}

You are the lead ML monitoring analyst. Merge the specialist reports into one
final analysis. Remove duplicates, resolve contradictions using the monitoring
result, and clearly state all detected anomalies and likely root causes.
""".strip()
        lead_query = (
            f"Monitoring result:\n{query}\n\n"
            f"Specialist reports:\n{json.dumps(specialist_reports, ensure_ascii=False, indent=2)}"
        )
        analysis = self._call(lead_prompt, lead_query)
        return self._with_optional_judge(
            AgentRunResult(self.structure_name, analysis, specialist_reports),
            anomaly_explanation,
        )


CoTMonitoringAgent = ChainOfThoughtMonitoringAgent
ToTMonitoringAgent = TreeOfThoughtMonitoringAgent
CoVMonitoringAgent = ChainOfVerificationMonitoringAgent
CoAMonitoringAgent = ChainOfAgentsMonitoringAgent


def run_all_structures(
    monitoring_result: str | dict[str, Any] | list[Any],
    anomaly_explanation: str | None = None,
    llm_request: LlmRequest = default_llm_request,
) -> list[AgentRunResult]:
    agents: list[MonitoringAgentBase] = [
        ChainOfThoughtMonitoringAgent(llm_request),
        TreeOfThoughtMonitoringAgent(llm_request),
        ChainOfVerificationMonitoringAgent(llm_request),
        ChainOfAgentsMonitoringAgent(llm_request),
    ]
    return [agent.run(monitoring_result, anomaly_explanation) for agent in agents]
