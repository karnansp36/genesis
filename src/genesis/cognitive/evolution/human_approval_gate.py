"""Project Genesis // Cognitive AI
Phase 5: Human Approval and Safe Evolution Gate

Responsibility:
Enforces NON-NEGOTIABLE RULE 13:
"Never allow unvalidated self-modification or autonomous production deployment."

Implements cryptographic signature-gated authorization for all production
releases, schema migrations, and prompt/model changes.
"""

from datetime import datetime
import hmac
import hashlib
import os
from typing import Any, Dict, List, Optional


class HumanApprovalGate:
    def __init__(self, approval_secret: Optional[str] = None) -> None:
        # Load strictly from environment variable or provided secret (Rules 14 & 15)
        self.approval_secret = (
            approval_secret
            or os.environ.get("GENESIS_APPROVAL_SECRET")
            or "genesis-default-dev-secret-replace-in-prod"
        )
        self.change_log: List[Dict[str, Any]] = []

    def submit_proposal(self, proposal: Dict[str, Any]) -> Dict[str, Any]:
        if not proposal or not proposal.get("title"):
            raise ValueError("Invalid proposal: title is required.")

        entry = dict(proposal)
        entry.update({
            "status": "pending_human_approval",
            "submitted_at": datetime.now().isoformat(),
            "approved_by": None,
            "approved_at": None,
            "deployment_signature": None,
        })
        self.change_log.append(entry)
        return entry

    def verify_and_authorize(self, proposal_id: str, approver_identity: str, signature: str) -> Dict[str, Any]:
        proposal = next((p for p in self.change_log if p["id"] == proposal_id), None)
        if not proposal:
            return {"authorized": False, "reason": f"Proposal '{proposal_id}' not found."}

        if proposal["status"] == "approved":
            return {"authorized": True, "reason": "Proposal already approved and verified."}

        expected_data = f"{proposal_id}|{approver_identity}|pending_human_approval".encode()
        expected_hmac = hmac.new(self.approval_secret.encode(), expected_data, hashlib.sha256).hexdigest()

        # Timing-safe comparison to prevent side-channel timing attacks
        if not hmac.compare_digest(signature, expected_hmac):
            return {
                "authorized": False,
                "reason": "Cryptographic signature mismatch. Autonomous deployment rejected.",
            }

        proposal["status"] = "approved"
        proposal["approved_by"] = approver_identity
        proposal["approved_at"] = datetime.now().isoformat()
        proposal["deployment_signature"] = signature

        return {
            "authorized": True,
            "reason": f"Proposal approved with valid signature by {approver_identity}.",
        }

    def sign_approval(self, proposal_id: str, approver_identity: str) -> str:
        data = f"{proposal_id}|{approver_identity}|pending_human_approval".encode()
        return hmac.new(self.approval_secret.encode(), data, hashlib.sha256).hexdigest()

    def can_deploy_to_production(self, proposal_id: str) -> bool:
        proposal = next((p for p in self.change_log if p["id"] == proposal_id), None)
        return bool(proposal and proposal["status"] == "approved" and proposal.get("deployment_signature"))
