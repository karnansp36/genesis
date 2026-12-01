"""Unit tests for EpisodicLedger cryptographic chaining and integrity."""

import pytest
from genesis.memory.events import EventType
from genesis.memory.ledger import EpisodicLedger, LedgerIntegrityError


def test_ledger_append_and_hash_chain(tmp_path):
    persistence = tmp_path / "ledger.jsonl"
    ledger = EpisodicLedger(persistence_path=persistence)

    ev1 = ledger.append(EventType.OBSERVATION, payload={"input": "test1"})
    assert ev1.sequence_number == 0
    assert ev1.prev_hash == "0" * 64
    assert len(ev1.event_hash) == 64

    ev2 = ledger.append(EventType.ACTION, payload={"action": "run"})
    assert ev2.sequence_number == 1
    assert ev2.prev_hash == ev1.event_hash

    assert ledger.verify_integrity() is True
    assert ledger.length == 2


def test_ledger_tamper_detection(tmp_path):
    persistence = tmp_path / "tamper_ledger.jsonl"
    ledger = EpisodicLedger(persistence_path=persistence)

    ledger.append(EventType.OBSERVATION, payload={"val": 1})
    ledger.append(EventType.ACTION, payload={"val": 2})

    # Tamper with internal event payload
    ledger._events[0].payload["val"] = 999

    with pytest.raises(LedgerIntegrityError):
        ledger.verify_integrity()
