"""Product price memory: OCR extraction of name / quantity / prices and Decimal price comparison."""
from __future__ import annotations

import difflib
import re
from dataclasses import asdict, dataclass, field
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation

from b_recall.skills.text_utils import Row, normalize_text

CUR = r"(?:INR|RS\.?|RS|\u20b9|RUPEES?)"
KW_MRP = r"(?:M\.?R\.?P\.?|MRP)"
KW_SELL = r"(?:OFFER(?: PRICE)?|SALE(?: PRICE)?|DEAL|NOW|SPECIAL|OUR PRICE|YOU PAY|SELLING PRICE|DISCOUNT(?:ED)? PRICE)"
KW_PRICE = r"(?:PRICE|RATE|COST)"
UNIT_MAP = {"KG": ("g", Decimal(1000)), "KGS": ("g", Decimal(1000)), "G": ("g", Decimal(1)), "GM": ("g", Decimal(1)),
            "GMS": ("g", Decimal(1)), "GRAM": ("g", Decimal(1)), "GRAMS": ("g", Decimal(1)),
            "ML": ("ml", Decimal(1)), "L": ("ml", Decimal(1000)), "LTR": ("ml", Decimal(1000)),
            "LITRE": ("ml", Decimal(1000)), "LITRES": ("ml", Decimal(1000)), "LITER": ("ml", Decimal(1000)),
            "PCS": ("pcs", Decimal(1)), "PIECES": ("pcs", Decimal(1)), "N": ("pcs", Decimal(1))}
QTY_RE = re.compile(r"(\d+(?:[.,]\d+)?)\s*(KGS?|GMS?|GRAMS?|G|ML|LTR|LITRES?|LITER|L|PCS|PIECES)\b")
LABEL_WORDS = re.compile(r"^(PRODUCT|ITEM|NAME|QTY|QUANTITY|NET\s*WT\.?|NET\s*QTY|WEIGHT|PRICE|MRP|OFFER)\s*[:.-]?\s*", re.I)


@dataclass
class PriceCandidate:
    amount: Decimal
    currency: str | None
    kind: str             # mrp | offer | price | unknown
    prominence: float
    raw: str


@dataclass
class ProductReading:
    name: str | None
    name_norm: str | None
    quantity_value: Decimal | None
    quantity_unit: str | None      # base unit: g | ml | pcs
    quantity_raw: str | None
    price: Decimal | None
    currency: str | None
    mrp: Decimal | None
    candidates: list = field(default_factory=list)
    ambiguous: bool = False
    reasons: list = field(default_factory=list)
    raw_text: str = ""
    confidence: float = 0.0

    def to_dict(self):
        d = asdict(self)
        for k in ("quantity_value", "price", "mrp"):
            d[k] = None if d[k] is None else str(d[k])
        d["candidates"] = [{**c, "amount": str(c["amount"])} if isinstance(c, dict) else c for c in d["candidates"]]
        return d


def _dec(s: str) -> Decimal | None:
    try:
        return Decimal(s.replace(",", "."))
    except InvalidOperation:
        return None


def norm_name(name: str) -> str:
    s = re.sub(r"[^a-z0-9 ]", " ", name.lower())
    return " ".join(s.split())


def fix_currency_glyphs(t: str) -> str:
    """Repair common OCR misreads of currency marks. The PP-OCRv5 recogniser often renders the rupee sign as 'F';
    'R.S.' and 'INR O' (letter O for zero) are also normalised. Misreads of the rupee sign as a digit ('7195')
    cannot be told apart from real digits and are NOT repaired."""
    t = re.sub(r"\bR\.S\.?(?=\s|\d|$)", "RS ", t)
    t = re.sub(r"\b(INR|RS)\s*O\b", r"\1 0", t)
    t = re.sub(r"(?<![A-Z0-9])F(?=\d{1,6}(?:[.,]\d{1,2})?\b)", "\u20b9", t)
    return t


def extract_product(rows: list[Row]) -> ProductReading:
    texts = [normalize_text(r.text) for r in rows]
    raw = " | ".join(texts)
    conf = sum(r.conf for r in rows) / len(rows) if rows else 0.0
    # quantity
    q_val = q_unit = q_raw = None
    for t in texts:
        m = QTY_RE.search(t)
        if m and not re.search(CUR, t):
            unit, mult = UNIT_MAP[m.group(2)]
            v = _dec(m.group(1))
            if v is not None:
                q_val, q_unit, q_raw = (v * mult).normalize(), unit, m.group(0)
                break
    # prices
    cands: list[PriceCandidate] = []
    price_rows: list = []
    for row, t in zip(rows, texts):
        tq = fix_currency_glyphs(QTY_RE.sub(" ", t))
        kind = "unknown"
        if re.search(KW_MRP, tq):
            kind = "mrp"
        elif re.search(KW_SELL, tq):
            kind = "offer"
        elif re.search(KW_PRICE, tq):
            kind = "price"
        has_cur = re.search(CUR, tq)
        if not has_cur and kind == "unknown":
            continue
        for m in re.finditer(r"(" + CUR + r")?\s*[:.-]?\s*(\d{1,3}(?:,\d{3})+(?:\.\d{1,2})?|\d{1,6}(?:\.\d{1,2})?)(?:\s*/-)?", tq):
            amt_s = m.group(2).replace(",", "") if re.search(r",\d{3}", m.group(2)) else m.group(2)
            amt = _dec(amt_s)
            if amt is None:
                continue
            cur = "INR" if (m.group(1) or has_cur) else None
            # when a row mixes MRP and an offer price ("MRP 550 OFFER 449"), split kinds by position
            k = kind
            if re.search(KW_MRP, tq) and re.search(KW_SELL, tq):
                before = tq[:m.start()]
                k = "offer" if re.search(KW_SELL, before.split("MRP")[-1]) else "mrp"
            cands.append(PriceCandidate(amt, cur, k, row.height, m.group(0).strip()))
            price_rows.append(row)
    price = mrp = None
    currency = None
    reasons = []
    ambiguous = False
    mrps = [c for c in cands if c.kind == "mrp"]
    sells = [c for c in cands if c.kind == "offer"] or [c for c in cands if c.kind == "price"]
    unknown = [c for c in cands if c.kind == "unknown"]
    if mrps:
        mrp = mrps[0].amount
    if sells:
        best = sorted(sells, key=lambda c: -c.prominence)[0]
        price, currency = best.amount, best.currency
    elif unknown:
        best = sorted(unknown, key=lambda c: -c.prominence)[0]
        price, currency = best.amount, best.currency
        distinct = {c.amount for c in unknown}
        if len(distinct) > 1:
            ambiguous = True
            reasons.append("multiple_prices")
    elif mrps:
        price, currency = mrps[0].amount, mrps[0].currency
        reasons.append("only_mrp_visible")
    if price is None:
        reasons.append("missing_price")
    elif currency is None:
        currency = (mrps[0].currency if mrps else None)
        if currency is None and re.search(KW_MRP, raw):
            currency = "INR"   # 'MRP' is an Indian Legal Metrology label; documented inference
            reasons.append("currency_inferred_from_MRP_label")
        if currency is None:
            reasons.append("missing_currency")
    # product name: most prominent row that is not a price / quantity / pure label
    name = None
    best_h = -1.0
    # the product name is read from the same label as the price (same column, above it); fall back to all rows
    pool = list(zip(rows, texts))
    if price_rows:
        pr = price_rows[0]
        same_label = [(r_, t_) for r_, t_ in pool if abs(r_.cx - pr.cx) < 6 * pr.height and r_.cy <= pr.cy + 1]
        if any(not re.search(CUR, t_) and len(re.sub(r"[^A-Z]", "", t_)) >= 3 for _, t_ in same_label):
            pool = same_label
    for row, t in pool:
        if re.search(CUR, t) or re.search(KW_MRP + "|" + KW_SELL, t) or re.fullmatch(r"[\d\W]+", t):
            continue
        tt = LABEL_WORDS.sub("", t)
        if QTY_RE.fullmatch(tt.strip()) or re.match(r"^(QTY|QUANTITY|NET)", t):
            continue
        if re.match(r"^PRICE", t):
            continue
        tt = QTY_RE.sub("", tt).strip(" :-")
        if len(re.sub(r"[^A-Z]", "", tt)) < 3:
            continue
        h = row.height * (1.5 if t.startswith("PRODUCT") else 1.0)
        if h > best_h:
            best_h, name = h, tt.title()
    return ProductReading(name, norm_name(name) if name else None, q_val, q_unit, q_raw, price, currency, mrp,
                          [asdict(c) for c in cands], ambiguous, reasons, raw, round(conf, 3))


def name_similarity(a: str, b: str) -> float:
    if not a or not b:
        return 0.0
    ta, tb = set(a.split()), set(b.split())
    jac = len(ta & tb) / len(ta | tb) if ta | tb else 0.0
    ratio = difflib.SequenceMatcher(None, a, b).ratio()
    # both token overlap and character similarity must be high: a variant word ("decaf")
    # lowers the token Jaccard, an OCR slip ("examp1e") only lowers the char ratio slightly
    return min(1.0, 0.5 * jac + 0.5 * ratio) if jac < 1.0 else 1.0


def money(d: Decimal) -> str:
    d = d.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    return str(d.quantize(Decimal(1))) if d == d.to_integral() else str(d)


def say_amount(d: Decimal, currency: str | None) -> str:
    if currency in (None, "INR"):
        return f"{money(d)} rupees" if currency == "INR" else f"{money(d)} (currency not shown)"
    return f"{money(d)} {currency}"


def compare_prices(prev: Decimal, prev_cur: str | None, cur: Decimal, cur_cur: str | None,
                   prev_qty=None, cur_qty=None, unit=None) -> dict:
    """Decimal comparison. Returns dict with response + numbers. Handles zero previous price
    and package-size normalisation (per 100 g / 100 ml / piece) without claiming a like-for-like saving."""
    res: dict = {"previous": str(prev), "current": str(cur), "comparable": True}
    cur_label = cur_cur or prev_cur
    if prev_cur and cur_cur and prev_cur != cur_cur:
        res.update(comparable=False, response=f"The currencies differ ({prev_cur} vs {cur_cur}); I can't compare them.")
        return res
    if prev_qty is not None and cur_qty is not None and prev_qty != cur_qty:
        base = Decimal(100) if unit in ("g", "ml") else Decimal(1)
        pu = prev / prev_qty * base
        cu = cur / cur_qty * base
        unit_s = f"100 {unit}" if unit in ("g", "ml") else "piece"
        res.update(comparable=False, normalized=True, prev_unit_price=money(pu), cur_unit_price=money(cu),
                   needs_confirmation=False)
        verdict = "cheaper" if cu < pu else ("more expensive" if cu > pu else "the same")
        res["response"] = (f"This is a different pack size ({money(cur_qty)} {unit} now versus {money(prev_qty)} {unit} before). "
                           f"Per {unit_s}, the previous price was {money(pu)} and the current price is {money(cu)}, "
                           f"so it is {verdict} per {unit_s}.")
        return res
    p_s, c_s = say_amount(prev, prev_cur or cur_label), say_amount(cur, cur_label)
    head = f"The previous price was {p_s}. The current price is {c_s}."
    diff = prev - cur
    if prev == 0:
        res.update(response=head + " The previous price was zero, so I can't calculate a percentage change.",
                   saving=str(diff), percent=None)
        return res
    pct = (abs(diff) / prev * 100).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    amt = say_amount(abs(diff), cur_label)
    if diff > 0:
        tail = f" You can save {amt}, approximately {pct} percent."
    elif diff < 0:
        tail = f" It is {amt} more expensive, approximately {pct} percent higher."
    else:
        tail = " The price has not changed."
    res.update(response=head + tail, saving=str(diff), percent=str(pct))
    return res
