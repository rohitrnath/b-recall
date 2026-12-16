from decimal import Decimal

import numpy as np
import pytest

from b_recall.agent import intent_parser
from b_recall.agent.state_machine import AgentStateMachine, SimClock
from b_recall.memory.database import blob_to_vec, vec_to_blob
from b_recall.skills.object_memory import decide
from b_recall.skills.product_memory import compare_prices, extract_product, fix_currency_glyphs
from b_recall.skills.text_utils import Row

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("text,intent", [
    ("where did i park my car", "recall_parking"),
    ("did i park my car on level two", "recall_parking"),
    ("remember where i parked", "remember_parking"),
    ("is this where i parked", "verify_parking"),
    ("clear my parking", "clear_parking"),
    ("remember this as my work bottle", "register_object"),
    ("where is my work bottle", "recall_object"),
    ("is this my work bottle", "recognize_object"),
    ("remember this price", "remember_product_price"),
    ("is this cheaper than last time", "compare_product_price"),
    ("yes", "confirm"), ("no", "cancel"),
    ("forget my work bottle", "forget_memory"),
])
def test_intents(text, intent):
    assert intent_parser.parse(text).name == intent


def test_unknown_intent():
    assert intent_parser.parse("sing me a song about the weather").name not in (
        "remember_parking", "register_object", "remember_product_price", "confirm")


def test_decide_thresholds():
    assert decide({}, 0.5, 0.05).status == "empty"
    assert decide({1: 0.4}, 0.5, 0.05).status == "unknown"
    assert decide({1: 0.80, 2: 0.79}, 0.5, 0.05).status == "ambiguous"
    d = decide({1: 0.80, 2: 0.60}, 0.5, 0.05)
    assert d.status == "match" and d.object_id == 1


def test_embedding_blob_roundtrip():
    v = np.random.default_rng(0).standard_normal(1024).astype(np.float32)
    blob, dim, dt = vec_to_blob(v)
    assert dim == 1024 and np.array_equal(blob_to_vec(blob, dim, dt), v)


def test_fsm_timeout_and_new_command_cancels():
    clk = SimClock(0.0)
    fsm = AgentStateMachine(clk, 10.0)
    saved = []
    fsm.set_pending("x", {}, lambda: saved.append(1) or "done")
    clk.advance(11)
    fsm.begin_command(True)
    status, _ = fsm.resolve(True)
    assert saved == []  # expired confirmation must not commit
    fsm.set_pending("x", {}, lambda: saved.append(1) or "done")
    fsm.begin_command(False)          # a new command cancels the pending action
    assert fsm.pending is None and saved == []


def test_price_compare_decimal_and_zero():
    r = compare_prices(Decimal("499"), "INR", Decimal("449"), "INR")
    assert r["saving"] == "50" and r["percent"] == "10.02"
    r = compare_prices(Decimal("0"), "INR", Decimal("10"), "INR")
    assert r["percent"] is None and "zero" in r["response"]
    r = compare_prices(Decimal("100"), "INR", Decimal("100"), "INR")
    assert "not changed" in r["response"]
    r = compare_prices(Decimal("100"), "INR", Decimal("110"), "INR")
    assert "more expensive" in r["response"]


def rows(*texts):
    return [Row(t, 0.99, 30.0 - i, 100.0, 40.0 * (i + 1)) for i, t in enumerate(texts)]


def test_extract_mrp_and_offer():
    rd = extract_product(rows("EXAMPLE COFFEE", "500 G", "MRP 550", "OFFER INR 449"))
    assert rd.price == Decimal("449") and rd.mrp == Decimal("550") and rd.currency == "INR"


def test_extract_multiple_prices_flagged():
    rd = extract_product(rows("EXAMPLE COFFEE", "500 G", "RS 499 RS 449"))
    assert rd.ambiguous and "multiple_prices" in rd.reasons


def test_extract_missing_price_and_currency():
    assert "missing_price" in extract_product(rows("EXAMPLE COFFEE", "500 G")).reasons
    rd = extract_product(rows("EXAMPLE COFFEE", "500 G", "PRICE 499"))
    assert rd.price == Decimal("499") and rd.currency is None and "missing_currency" in rd.reasons


def test_rupee_glyph_repair():
    assert fix_currency_glyphs("F180") == "\u20b9180"
    assert fix_currency_glyphs("INRO") == "INR 0"
    assert fix_currency_glyphs("FIRST 12") == "FIRST 12"
