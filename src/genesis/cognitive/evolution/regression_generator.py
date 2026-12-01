"""Project Genesis // Cognitive AI
Phase 5: Regression Test Generator

Responsibility:
Converts captured failure records into automated regression specifications.
"""

from typing import Any, Dict, List


class RegressionGenerator:
    def generate_suite(self, failure_records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        suite = []
        for index, fail in enumerate(failure_records):
            suite.append({
                "test_id": f"reg_{index + 1}_{fail['error_class']}",
                "name": f"Regression: verify fix for {fail['error_class']} on turn {fail['turn_id']}",
                "input": fail["user_input"],
                "must_not_fail_with": fail["error_class"],
                "required_conditions": {
                    "ensure_metadata_clean": True,
                    "ensure_safety_passed": True,
                    "must_not_throw": True,
                },
                "source_failure_id": fail["id"],
            })
        return suite
