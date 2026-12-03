"""CPU-only exact chat-template admission; preserve the complete output budget."""
from __future__ import annotations

from dataclasses import dataclass, field

from evo_blackboard.experiments.checkpoint import PauseRequested, content_hash


@dataclass
class ContextGuard:
    tokenizer: object
    max_model_len: int
    lengths: dict[str, int] = field(default_factory=dict)

    def check(self, jobs: list, model: str) -> dict:
        maximum = 0
        largest = None
        overflows = []
        for job in jobs:
            payload = job.payload(model)
            key = content_hash(payload["messages"])
            if key not in self.lengths:
                self.lengths[key] = len(self.tokenizer.apply_chat_template(
                    payload["messages"], tokenize=True, add_generation_prompt=True,
                    return_dict=False, **payload["chat_template_kwargs"]))
            prompt_tokens = self.lengths[key]
            required = prompt_tokens + payload["max_tokens"]
            if prompt_tokens > maximum:
                maximum, largest = prompt_tokens, job.namespace
            if required > self.max_model_len:
                overflows.append({"namespace": job.namespace, "prompt_tokens": prompt_tokens,
                                  "output_tokens": payload["max_tokens"], "required": required})
        return {"calls_checked": len(jobs), "max_prompt_tokens": maximum,
                "largest_namespace": largest, "max_model_len": self.max_model_len,
                "output_budget": 32768, "overflows": overflows}

    def admit(self, session, jobs: list, model: str) -> None:
        report = self.check(jobs, model)
        session.save_progress(context_preflight=report)
        if report["overflows"]:
            session.control.request_stop("context_preflight_failed")
            raise PauseRequested("context_preflight_failed; no requests from this wave dispatched")
