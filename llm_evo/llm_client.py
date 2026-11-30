"""Model-agnostic OpenAI-compatible LLM client with token/latency ledger.

Supports any OpenAI-compatible Chat Completions endpoint (e.g., OpenAI, DeepSeek,
Qwen/DashScope, vLLM, Ollama, etc.). Credentials are loaded exclusively from
environment variables or a local `.env` file (never hardcoded in source code).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import re
import time
from typing import Dict, List, Optional
import requests


def _load_dotenv(env_path: Optional[Path] = None) -> None:
    """Lightweight .env loader (does not overwrite already-set env vars)."""
    candidates = []
    if env_path is not None:
        candidates.append(env_path)
    candidates.append(Path(__file__).resolve().parents[1] / ".env")
    for p in candidates:
        if p.is_file():
            for line in p.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                k = k.strip()
                v = v.strip().strip('"').strip("'")
                if k and k not in os.environ:
                    os.environ[k] = v
            break


@dataclass
class LLMCallRecord:
    """Audit record for each offline LLM API call."""

    tag: str
    model: str
    temperature: float
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    latency_sec: float
    success: bool
    error: Optional[str] = None


def strip_think_tags(text: str) -> str:
    """Remove optional <think>...</think> reasoning blocks returned by reasoning models."""
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()


def extract_python_code(text: str) -> str:
    """Extract Python code from markdown fenced blocks or raw text."""
    cleaned = strip_think_tags(text)
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", cleaned, flags=re.DOTALL | re.IGNORECASE)
    if blocks:
        return max(blocks, key=len).strip()
    return cleaned.strip()


def extract_json_block(text: str) -> Optional[dict]:
    """Robustly extract a JSON object from LLM output."""
    cleaned = strip_think_tags(text)
    blocks = re.findall(r"```(?:json)?\s*\n(.*?)```", cleaned, flags=re.DOTALL | re.IGNORECASE)
    for blk in blocks:
        try:
            return json.loads(blk.strip())
        except Exception:
            pass
    try:
        return json.loads(cleaned)
    except Exception:
        pass
    m = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    if m:
        try:
            return json.loads(m.group(0))
        except Exception:
            pass
    return None


class LLMClient:
    """Generic OpenAI-compatible HTTP client with retries and usage logging."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        model_id: Optional[str] = None,
        timeout_sec: float = 120.0,
        max_retries: int = 5,
    ) -> None:
        _load_dotenv()
        self.api_key = (
            api_key
            or os.environ.get("LLM_API_KEY", "")
            or os.environ.get("OPENAI_API_KEY", "")
        )
        self.base_url = base_url or os.environ.get(
            "LLM_BASE_URL", "https://api.openai.com/v1/chat/completions"
        )
        self.model_id = model_id or os.environ.get("LLM_MODEL_ID", "gpt-4o-mini")
        self.timeout_sec = float(timeout_sec)
        self.max_retries = int(max_retries)
        self.records: List[LLMCallRecord] = []

    def chat(
        self,
        user_prompt: str,
        system_prompt: str = (
            "You are an expert in operations research, deep reinforcement learning, "
            "and industrial job shop scheduling."
        ),
        temperature: float = 0.2,
        max_tokens: int = 2048,
        tag: str = "call",
        model_override: Optional[str] = None,
    ) -> str:
        """Send an OpenAI-compatible chat completion request and record telemetry."""
        model = model_override or self.model_id
        if not self.api_key:
            raise RuntimeError(
                "Missing API key: set LLM_API_KEY (or OPENAI_API_KEY) in environment or .env"
            )

        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
            "Connection": "close",
        }
        payload: Dict[str, object] = {
            "model": model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": float(temperature),
            "max_tokens": int(max_tokens),
        }

        last_err = None
        for attempt in range(1, self.max_retries + 1):
            t0 = time.perf_counter()
            try:
                resp = requests.post(
                    self.base_url,
                    headers=headers,
                    json=payload,
                    timeout=self.timeout_sec,
                )
                resp.raise_for_status()
                body = resp.json()
                latency = time.perf_counter() - t0

                content = body["choices"][0]["message"]["content"]
                usage = body.get("usage", {})
                p_tok = int(usage.get("prompt_tokens", 0))
                c_tok = int(usage.get("completion_tokens", 0))
                t_tok = int(usage.get("total_tokens", p_tok + c_tok))

                self.records.append(
                    LLMCallRecord(
                        tag=tag,
                        model=model,
                        temperature=float(temperature),
                        prompt_tokens=p_tok,
                        completion_tokens=c_tok,
                        total_tokens=t_tok,
                        latency_sec=latency,
                        success=True,
                    )
                )
                return content
            except Exception as e:
                latency = time.perf_counter() - t0
                last_err = str(e)
                self.records.append(
                    LLMCallRecord(
                        tag=f"{tag}_try{attempt}",
                        model=model,
                        temperature=float(temperature),
                        prompt_tokens=0,
                        completion_tokens=0,
                        total_tokens=0,
                        latency_sec=latency,
                        success=False,
                        error=last_err,
                    )
                )
                if attempt < self.max_retries:
                    time.sleep(min(8.0, 1.5 * attempt))

        raise RuntimeError(f"LLM call '{tag}' failed after {self.max_retries} attempts: {last_err}")

    def usage_summary(self) -> Dict[str, object]:
        ok_recs = [r for r in self.records if r.success]
        return {
            "model_id": self.model_id,
            "total_calls": len(self.records),
            "successful_calls": len(ok_recs),
            "failed_calls": len(self.records) - len(ok_recs),
            "prompt_tokens": sum(r.prompt_tokens for r in ok_recs),
            "completion_tokens": sum(r.completion_tokens for r in ok_recs),
            "total_tokens": sum(r.total_tokens for r in ok_recs),
            "total_latency_sec": round(sum(r.latency_sec for r in self.records), 3),
        }

    def save_usage_log(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "summary": self.usage_summary(),
            "records": [asdict(r) for r in self.records],
        }
        path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


class MockLLMClient(LLMClient):
    """Deterministic zero-cost mock LLM client for offline CI/unit tests."""

    def __init__(self) -> None:
        super().__init__(api_key="mock-key", base_url="mock://local", model_id="mock-llm-v1")
        self._rule_counter = 0
        self._reward_counter = 0

    def chat(
        self,
        user_prompt: str,
        system_prompt: str = "",
        temperature: float = 0.0,
        max_tokens: int = 2048,
        tag: str = "mock",
        model_override: Optional[str] = None,
    ) -> str:
        t0 = time.perf_counter()
        if "critic" in tag or "reflect" in tag:
            out = json.dumps(
                {
                    "diagnosis": "Mock diagnosis: balance slack urgency, SDST setup avoidance, and breakdown recovery.",
                    "archetypes": [
                        {"name": "urgency_setup_blend", "focus": "Joint weighted slack and SDST penalty"},
                        {"name": "breakdown_fast_track", "focus": "Accelerate breakdown-affected high-weight ops"},
                    ],
                },
                ensure_ascii=False,
            )
        elif "reward" in tag:
            idx = self._reward_counter
            self._reward_counter += 1
            alpha = 0.005 * (idx + 1)
            out = f"""```python
def evolved_reward(prev_metrics, curr_metrics, step_info, done, final_objs=None):
    delta_tard = prev_metrics.estimated_twt_visible - curr_metrics.estimated_twt_visible
    r_step = max(-1.5, min(1.5, delta_tard / 60.0))
    r_setup = -{alpha:.4f} * float(step_info.get("setup_time", 0.0))
    r_term = (-float(final_objs["twt"]) / 80.0) if (done and final_objs is not None) else 0.0
    return float(r_step + r_setup + r_term)
```"""
        else:
            idx = self._rule_counter
            self._rule_counter += 1
            setup_w = [0.5, 1.8, 0.2, 1.2][idx % 4]
            bd_w = [10.0, 2.0, 30.0, 5.0][idx % 4]
            out = f"""```python
def evolved_rule(snapshot):
    now = snapshot.now
    best_pair = snapshot.feasible_pairs[0]
    best_score = -1e18
    for jid, mid in snapshot.feasible_pairs:
        job = snapshot.visible_jobs[jid]
        pt = snapshot.get_proc_time(jid, mid)
        st = snapshot.get_setup_time(mid, jid)
        exec_t = max(1e-3, pt + {setup_w:.2f} * st)
        slack = job.due_date - now - job.remaining_mean_proc_time
        urgency = job.weight * (1.0 + max(0.0, -slack) / max(1.0, job.remaining_mean_proc_time))
        bd_bonus = {bd_w:.1f} * job.weight if job.affected_by_breakdown else 0.0
        score = (urgency + bd_bonus) / exec_t
        if score > best_score:
            best_score = score
            best_pair = (jid, mid)
    return best_pair
```"""
        self.records.append(
            LLMCallRecord(
                tag=tag,
                model=self.model_id,
                temperature=temperature,
                prompt_tokens=100,
                completion_tokens=120,
                total_tokens=220,
                latency_sec=time.perf_counter() - t0,
                success=True,
            )
        )
        return out
