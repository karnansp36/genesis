"""AURA Cognitive Communication System (CCS) v1.0.

The CCS is AURA's natural language interface — a 7-subsystem pipeline
that enables human conversation without pretrained LLMs.

Pipeline: Input → Perception → Semantics → Representation → Dialogue → Cognitive → Response → Generation → Output
"""
from .gateway import CommunicationGateway

__all__ = ["CommunicationGateway"]
