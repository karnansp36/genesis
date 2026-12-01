"""Project Genesis // Cognitive AI
Phase 5: Failure Capture and Error Classification

Responsibility:
Captures failed interactions, misclassifications, and safety flags,
indexing them for regression generation and architectural review.
"""

from datetime import datetime
import hashlib
import time
from typing import Any, Dict, List, Optional


class FailureCapture:
    def __init__(self) -> None:
        self.failures: List[Dict[str, Any]] = []

    def capture(
        self,
        turn_id: str,
        user_input: str,
        error_class: str,
        diagnostic_context: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        fail_id = f"fail_{int(time.time() * 1000)}_{hashlib.md5(user_input.encode()).hexdigest()[:5]}"
        record = {
            "id": fail_id,
            "timestamp": datetime.now().isoformat(),
            "turn_id": turn_id,
            "user_input": user_input,
            "error_class": error_class,
            "diagnostic_context": diagnostic_context or {},
            "resolved": False,
        }
        self.failures.append(record)
        return record

    def get_failures(self, error_class: Optional[str] = None) -> List[Dict[str, Any]]:
        if not error_class:
            return list(self.failures)
        return [f for f in self.failures if f["error_class"] == error_class]

    def export_candidate_test_cases(self) -> List[Dict[str, Any]]:
        return [
            {
                "source_failure_id": f["id"],
                "input": f["user_input"],
                "error_class": f["error_class"],
                "context": f["diagnostic_context"],
            }
            for f in self.failures
        ]
