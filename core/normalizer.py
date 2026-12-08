"""Bilingual (FR/EN) grocery offer normalizer, unit/promo parser, and canonical ingredient mapper."""

from __future__ import annotations

import hashlib
import re
import unicodedata
from decimal import Decimal
from typing import Literal

from core.models import (
    NormalizedOffer,
    NutrientEntry,
    RawOffer,
    round_cents_decimal,
    round_decimal_to_cents,
    thursday_snapshot_week,
)

LB_TO_GRAMS = Decimal("453.59237")
LB_PER_KG = Decimal("2.20462262185")

NON_FOOD_CATEGORY_HINTS = {
    "health & beauty",
    "health and beauty",
    "pharmacy",
    "pharmacie",
    "household",
    "entretien ménager",
    "pets",
    "pet supplies",
    "animalerie",
    "electronics",
    "électronique",
    "hardware",
    "quincaillerie",
    "automotive",
    "toys",
    "apparel",
    "home & garden",
    "baby care",
}

NON_FOOD_KEYWORDS = (
    "nourriture pour chat",
    "nourriture pour chien",
    "gâteries pour chien",
    "gâteries pour chat",
    "croquettes",
    "cat food",
    "dog food",
    "cat litter",
    "litière",
    "détergent",
    "lessive",
    "laundry",
    "dish soap",
    "savon à vaisselle",
    "savon pour",
    "gel douche",
    "shampoing",
    "shampoo",
    "revitalisant",
    "conditioner",
    "dentifrice",
    "toothpaste",
    "brosse à dents",
    "papier hygiénique",
    "toilet paper",
    "essuie-tout",
    "paper towel",
    "mouchoirs",
    "facial tissue",
    "couches",
    "diapers",
    "javellisant",
    "bleach",
    "nettoyant",
    "cleaner",
    "sac à ordures",
    "garbage bag",
    "ibuprofène",
    "acetaminophen",
    "advil",
    "tylenol",
    "vitamine",
    "vitamin",
    "déodorant",
    "deodorant",
    "baume à lèvres",
    "lip balm",
    "lotion",
    "crème hydratante",
    "rasoir",
    "razor",
    "piles",
    "batteries",
    "ampoule",
    "light bulb",
    "engrais",
    "fertilizer",
    "gaterie",
    "gateries",
    "granules",
    "kibble",
    "nougat",
    "bonbon",
    "candy",
)

KNOWN_BRANDS = (
    "maple leaf",
    "prime",
    "flamingo",
    "exceldor",
    "olymel",
    "schneiders",
    "natrel",
    "lactantia",
    "québon",
    "quebon",
    "sealtest",
    "beatrice",
    "black diamond",
    "p'tit québec",
    "ptit quebec",
    "saputo",
    "balderson",
    "oka",
    "liberté",
    "liberte",
    "oikos",
    "activia",
    "astro",
    "st-hubert",
    "barilla",
    "catelli",
    "primo",
    "uncut",
    "tilda",
    "dainty",
    "ben's original",
    "rooster",
    "fontaine santé",
    "sunrise",
    "unisoya",
    "kraft",
    "burnbrae",
    "fermes burnbrae",
    "selection",
    "irresistibles",
    "sans nom",
    "no name",
    "le choix du président",
    "president's choice",
    "pc",
    "compliments",
    "great value",
    "mon marché fraîcheur",
    "our finest",
    "notre excellence",
    "kirkland signature",
    "anchor's bay",
    "golden ripe",
)

PRIVATE_LABEL_BRANDS = {
    "selection",
    "irresistibles",
    "sans nom",
    "no name",
    "le choix du président",
    "president's choice",
    "pc",
    "compliments",
    "great value",
    "mon marché fraîcheur",
    "our finest",
    "notre excellence",
    "kirkland signature",
}

APPLE_VARIETIES = (
    "cortland",
    "mcintosh",
    "macintosh",
    "gala",
    "honeycrisp",
    "empire",
    "spartan",
    "golden",
    "jaune",
    "granny smith",
    "fuji",
    "ambrosia",
    "paula red",
    "lobo",
    "pink lady",
)

AMBIGUOUS_PROMO_PATTERNS = (
    re.compile(r"\bbogo\b", re.I),
    re.compile(r"2e\s*[àa]\s*\d+\s*%", re.I),
    re.compile(r"deuxi[eè]me\s*[àa]\s*\d+\s*%", re.I),
    re.compile(r"jusqu['’]?[àa]\s*\d+\s*%\s*(de\s*rabais|off)", re.I),
    re.compile(r"rabais\s*post[- ]?achat|mail[- ]?in\s*rebate", re.I),
    re.compile(r"liquidation|clearance", re.I),
)


def strip_accents(text: str) -> str:
    expanded = (
        text.replace("œ", "oe")
        .replace("Œ", "OE")
        .replace("æ", "ae")
        .replace("Æ", "AE")
    )
    nfkd = unicodedata.normalize("NFKD", expanded)
    return "".join(ch for ch in nfkd if not unicodedata.combining(ch)).lower()


def clean_space(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _parse_number(num_str: str) -> float:
    return float(num_str.replace(",", ".").replace(" ", ""))


def is_non_food(raw_name: str, category_hint: str | None, merchant_name: str) -> bool:
    hint_l = (category_hint or "").lower()
    for bad in NON_FOOD_CATEGORY_HINTS:
        if bad in hint_l:
            return True
    text_l = raw_name.lower()
    text_noacc = strip_accents(raw_name)
    for kw in NON_FOOD_KEYWORDS:
        if kw in text_l or strip_accents(kw) in text_noacc:
            return True
    # Pharmacy / hardware / pet / music banners
    if strip_accents(merchant_name) in {"home hardware", "canadian tire", "rona", "mondou", "renault-bray", "long & mcquade musical instruments"}:
        return True
    if strip_accents(merchant_name) in {"pharmaprix", "jean coutu", "brunet", "familiprix"}:
        food_signals = ("lait", "milk", "oeuf", "œuf", "egg", "beurre", "butter", "fromage", "cheese", "pain", "bread", "yogourt", "yogurt", "beurre d'arachide")
        if not any(fs in text_noacc for fs in food_signals):
            return True
    return False


def extract_brand(raw_name: str, explicit_brand: str | None = None) -> tuple[str | None, bool]:
    if explicit_brand and explicit_brand.strip():
        b_clean = explicit_brand.strip()
        is_priv = strip_accents(b_clean) in {strip_accents(x) for x in PRIVATE_LABEL_BRANDS}
        return b_clean, is_priv
    text_l = raw_name.lower()
    text_na = strip_accents(raw_name)
    for b in sorted(KNOWN_BRANDS, key=len, reverse=True):
        b_na = strip_accents(b)
        if re.search(rf"(?<![a-z0-9]){re.escape(b_na)}(?![a-z0-9])", text_na):
            is_priv = b_na in {strip_accents(x) for x in PRIVATE_LABEL_BRANDS}
            return b.title() if b != "pc" else "PC", is_priv
    return None, False


def extract_variety(raw_name: str) -> str | None:
    na = strip_accents(raw_name)
    for v in APPLE_VARIETIES:
        if re.search(rf"\b{re.escape(strip_accents(v))}\b", na):
            return v.title()
    for v in ("atlantic", "atlantique", "sockeye", "coho", "russet", "rouge", "red", "blanche", "white", "basmati", "jasmin", "jasmine", "romaine", "iceberg", "anglais", "english", "libanais", "lebanese"):
        if re.search(rf"\b{re.escape(v)}\b", na):
            return v.title()
    return None


def parse_offer_conditions(text: str) -> dict[str, object]:
    """Parse quantity limits, minimum purchases, memberships, and ambiguous promo signals."""
    na = strip_accents(text)
    limit: int | None = None
    min_qty: int = 1
    membership: str | None = None
    ambiguous = False

    m_lim = re.search(r"(?:lim(?:ite)?\.?|limit|max(?:imum)?\.?)\s*(?:de\s*)?(\d+)\b", na)
    if m_lim:
        limit = int(m_lim.group(1))

    m_min = re.search(r"(?:min(?:imum)?\.?|achat\s*min(?:imum)?\.?)\s*(?:de\s*)?(\d+)\b", na)
    if m_min:
        min_qty = max(min_qty, int(m_min.group(1)))

    if re.search(r"\bmoi\b|carte\s*moi|prix\s*moi|promotions\s*moi", na):
        membership = "moi"
    elif "pc optimum" in na or "optimum" in na and "pc" in na:
        membership = "pc_optimum"
    elif "costco" in na:
        membership = "costco"
    elif re.search(r"prix\s*membre|member\s*(?:only|price)", na):
        membership = "member"

    for pat in AMBIGUOUS_PROMO_PATTERNS:
        if pat.search(text):
            ambiguous = True
            break

    return {
        "quantity_limit": limit,
        "min_purchase_qty": min_qty,
        "membership_required": membership,
        "promo_ambiguous": ambiguous,
    }


def parse_multipack_or_size(text: str) -> tuple[float | None, Literal["g", "ml", "count"] | None, str]:
    """Extract fixed package quantity and unit (`g`, `ml`, or `count`)."""
    # 1. Multi-pack like `3 x 170 g` or `4x125ml` or `6 x 200 ml`
    m_multi = re.search(
        r"(\d+)\s*[x×]\s*(\d+(?:[.,]\d+)?)\s*(kg|g|ml|l|oz|lb)\b",
        text,
        flags=re.I,
    )
    if m_multi:
        cnt = int(m_multi.group(1))
        val = Decimal(m_multi.group(2).replace(",", "."))
        unit_raw = m_multi.group(3).lower()
        total_val, unit_norm = _convert_unit_decimal(val * cnt, unit_raw)
        if unit_norm:
            return float(total_val), unit_norm, f"{cnt}x{val}{unit_raw}"

    # 2. Range size like `400-454 g` -> treat cautiously or pick lower/flag; handle single mass/volume first
    # Look for explicit mass/volume e.g. `1,5 kg`, `454 g`, `900 ml`, `2 L`, `2 lb` (avoid `/lb` or `/kg` rates!)
    # Strip rate expressions like `$4.99/lb`, `/lb`, `/kg`, `10,52$/kg` before finding package size
    text_no_rates = re.sub(r"\d+[.,]\d+\s*\$?\s*/\s*(?:lb|lbs|kg|100\s*g|un|ch|ea)\b", " ", text, flags=re.I)
    text_no_rates = re.sub(r"/\s*(?:lb|lbs|kg|100\s*g|un|ch|ea)\b", " ", text_no_rates, flags=re.I)
    text_no_rates = re.sub(r"\d+[.,]\d+\s*\$\s*(?:lb|kg)\b", " ", text_no_rates, flags=re.I)

    m_mv = re.search(
        r"(?<![/\d.])(\d+(?:[.,]\d+)?)\s*(kg|g|ml|l)\b",
        text_no_rates,
        flags=re.I,
    )
    if m_mv:
        val = Decimal(m_mv.group(1).replace(",", "."))
        unit_raw = m_mv.group(2).lower()
        total_val, unit_norm = _convert_unit_decimal(val, unit_raw)
        if unit_norm and float(total_val) > 0:
            return float(total_val), unit_norm, m_mv.group(0)

    # 3. Package weight in lbs e.g. `Sac 2 lb`, `2 lb` (only if not `/lb` rate)
    m_lb = re.search(r"(?<![/\d.$])(\d+(?:[.,]\d+)?)\s*(?:lb|lbs)\b", text_no_rates, flags=re.I)
    if m_lb:
        val = Decimal(m_lb.group(1).replace(",", "."))
        total_val, unit_norm = _convert_unit_decimal(val, "lb")
        if unit_norm and float(total_val) > 0:
            return float(total_val), unit_norm, m_lb.group(0)

    # 4. Count formats: `12 un`, `12 unités`, `Paquet de 6`, `Pqt de 3`, `sac de 12`, `douzaine`, `12 pk`, `12 ct`
    m_cnt1 = re.search(r"\b(\d+)\s*(?:un|unit[eé]s?|pk|pack|ct|morceaux|tranches)\b", text_no_rates, flags=re.I)
    if m_cnt1:
        cnt = int(m_cnt1.group(1))
        if 1 <= cnt <= 200:
            return float(cnt), "count", m_cnt1.group(0)

    m_cnt2 = re.search(r"\b(?:paquet|pqt|bo[îi]te|sac|lot|caisse)\s*(?:de\s*)?(\d+)\b", text_no_rates, flags=re.I)
    if m_cnt2:
        cnt = int(m_cnt2.group(1))
        if 1 <= cnt <= 200:
            return float(cnt), "count", m_cnt2.group(0)

    if re.search(r"\b(?:douzaine|dz)\b|\b12\s*(?:oeufs|œufs|eggs)\b", text_no_rates, flags=re.I):
        return 12.0, "count", "12 un"

    if re.search(r"\b(?:par\s*unit[eé]|ch|chacun|each|ea)\b", text, flags=re.I):
        return 1.0, "count", "1 un"

    return None, None, ""


def _convert_unit_decimal(val: Decimal, unit_raw: str) -> tuple[Decimal, Literal["g", "ml", "count"] | None]:
    u = unit_raw.lower()
    if u == "g":
        return val, "g"
    if u == "kg":
        return val * Decimal("1000"), "g"
    if u in ("lb", "lbs"):
        return (val * LB_TO_GRAMS).quantize(Decimal("0.01")), "g"
    if u == "oz":
        return (val * Decimal("28.349523125")).quantize(Decimal("0.01")), "g"
    if u == "ml":
        return val, "ml"
    if u == "l":
        return val * Decimal("1000"), "ml"
    return val, None


def parse_price_rate_and_promo(
    raw: RawOffer,
) -> dict[str, object]:
    """Determine price type, variable-weight rate status, multi-buy promo rules, and normalized price."""
    combined_price_text = " ".join(
        x for x in [raw.pre_price_text or "", raw.post_price_text or "", raw.sale_story or "", raw.raw_description_weight, raw.offer_conditions] if x
    )
    conds = parse_offer_conditions(combined_price_text + " " + raw.raw_name)

    # Determine base effective price in cents (prefer explicit loyalty ONLY if caller chooses later? No, retain all 3 + effective!)
    # Effective non-member / best price stored transparently:
    effective_cents = raw.current_price_cents
    price_type: Literal["regular", "promo", "loyalty", "baseline", "unknown"] = "unknown"

    if raw.source_mode == "manual_baseline":
        price_type = "baseline"
    elif raw.promo_price_cents is not None and (
        raw.regular_price_cents is None or raw.promo_price_cents <= raw.regular_price_cents
    ):
        effective_cents = raw.promo_price_cents
        price_type = "promo"
    elif raw.loyalty_price_cents is not None and effective_cents is None:
        effective_cents = raw.loyalty_price_cents
        price_type = "loyalty"
        conds["membership_required"] = conds["membership_required"] or (raw.loyalty_program or "member")
    elif raw.current_price_cents is not None:
        if raw.regular_price_cents and raw.current_price_cents < raw.regular_price_cents:
            price_type = "promo"
        elif raw.sale_story:
            price_type = "promo"
        else:
            price_type = "regular"
    elif raw.regular_price_cents is not None:
        effective_cents = raw.regular_price_cents
        price_type = "regular"

    # Check if loyalty price is lower than promo/regular (stored on offer; optimizer decides based on household.memberships)
    if raw.loyalty_price_cents is not None and raw.promo_price_cents is None and raw.regular_price_cents is not None:
        if raw.loyalty_price_cents < raw.regular_price_cents:
            # Keep regular_price_cents intact and loyalty_price_cents intact; if current_price_cents == loyalty_price_cents, tag loyalty
            if effective_cents == raw.loyalty_price_cents:
                price_type = "loyalty"
                conds["membership_required"] = conds["membership_required"] or (raw.loyalty_program or "member")

    # Parse multi-buy expressions: e.g. pre_price_text="2/" with current_price=5.00, OR "2/$5", "2 pour 5$", "3/$10"
    promo_qty: int | None = None
    promo_total_cents: int | None = None
    checkout_price_unknown = False
    pre_t = (raw.pre_price_text or "").strip()

    # Detect discount-only ads ("Save $4", "Économisez 4$", "4$ de rabais", "$4 off") where checkout price is unknown
    na_price_text = strip_accents(combined_price_text)
    na_pre = strip_accents(pre_t)
    m_disc = re.search(
        r"(?:\b(?:save|economisez|rabais(?:\s+de)?|instant\s+savings?)\s*\$?\s*(\d+(?:[.,]\d{1,2})?)\s*\$?|\b(\d+(?:[.,]\d{1,2})?)\s*\$\s*(?:off|de\s*rabais)\b|\$\s*(\d+(?:[.,]\d{1,2})?)\s*off\b)",
        na_price_text,
        flags=re.I,
    )
    pre_is_save_only = bool(re.match(r"^(?:save|economisez|rabais(?:\s+de)?)\s*\$?$", na_pre))
    if (m_disc or pre_is_save_only) and raw.promo_price_cents is None and raw.regular_price_cents is None:
        disc_cents: int | None = None
        if m_disc:
            raw_amt = next((g for g in m_disc.groups() if g), None)
            if raw_amt:
                disc_cents = round_decimal_to_cents(Decimal(raw_amt.replace(",", ".")))
        if pre_is_save_only or raw.current_price_cents is None or (disc_cents is not None and raw.current_price_cents == disc_cents):
            checkout_price_unknown = True
            effective_cents = None
            price_type = "unknown"
            conds["promo_ambiguous"] = True
    m_pre_mult = re.match(r"^(\d+)\s*(?:/|pour|for)\s*$", pre_t, flags=re.I)
    if m_pre_mult and effective_cents is not None:
        promo_qty = int(m_pre_mult.group(1))
        promo_total_cents = effective_cents
    else:
        for txt in (raw.sale_story or "", raw.raw_description_weight, raw.raw_name, raw.offer_conditions):
            m_mb = re.search(
                r"\b(\d+)\s*(?:/|pour|for)\s*\$?\s*(\d+(?:[.,]\d{1,2})?)\s*\$?",
                txt,
                flags=re.I,
            )
            if m_mb:
                q_n = int(m_mb.group(1))
                tot_d = Decimal(m_mb.group(2).replace(",", "."))
                if 2 <= q_n <= 12 and tot_d > 0:
                    promo_qty = q_n
                    promo_total_cents = round_decimal_to_cents(tot_d)
                    break

    if promo_qty and promo_total_cents:
        # Check whether single unit is allowed or minimum purchase applies
        conds["min_purchase_qty"] = max(int(conds["min_purchase_qty"]), promo_qty)
        # Per-item effective cents when satisfying multi-buy:
        effective_single_cents = round_cents_decimal(Decimal(promo_total_cents) / Decimal(promo_qty))
        if effective_cents is None or effective_cents == promo_total_cents:
            effective_cents = effective_single_cents

    # Check if this price is a variable-weight RATE (`/lb`, `/kg`, `lb`, `kg`, `100g`)
    post_t = (raw.post_price_text or "").strip().lower()
    is_rate_lb = False
    is_rate_kg = False
    is_rate_100g = False

    if re.search(r"(?:^|/|\s)(?:lb|lbs)\b", post_t):
        is_rate_lb = True
    elif re.search(r"(?:^|/|\s)kg\b", post_t):
        is_rate_kg = True
    elif re.search(r"100\s*g\b", post_t):
        is_rate_100g = True
    else:
        # Check inline rate strings when no fixed package price was explicitly captured
        for txt in (raw.raw_description_weight, raw.raw_name):
            if re.search(r"\$\s*\d+[.,]\d+\s*/\s*lb|\d+[.,]\d+\s*\$\s*/\s*lb|/\s*lb\b", txt, flags=re.I):
                is_rate_lb = True
                break
            if re.search(r"\$\s*\d+[.,]\d+\s*/\s*kg|\d+[.,]\d+\s*\$\s*/\s*kg|/\s*kg\b", txt, flags=re.I):
                is_rate_kg = True
                break
            if re.search(r"/\s*100\s*g\b", txt, flags=re.I):
                is_rate_100g = True
                break

    # Explicit PA package-weight override: if raw_payload indicates PA fixed approximate pack with package price
    pa_pkg_cents = raw.raw_payload.get("pa_package_price_cents") if isinstance(raw.raw_payload, dict) else None
    pa_weight_g = raw.raw_payload.get("pa_weight_g") if isinstance(raw.raw_payload, dict) else None
    if pa_pkg_cents and pa_weight_g and int(pa_weight_g) > 0:
        is_rate_lb = False
        is_rate_kg = False
        is_rate_100g = False
        effective_cents = int(pa_pkg_cents)

    is_variable_weight_rate = is_rate_lb or is_rate_kg or is_rate_100g
    pkg_qty, pkg_unit, _size_tok = parse_multipack_or_size(raw.raw_name + " " + raw.raw_description_weight)

    if pa_weight_g and int(pa_weight_g) > 0:
        pkg_qty = float(pa_weight_g)
        pkg_unit = "g"

    package_price_cents: int | None = None
    unit_basis: Literal["100g", "100ml", "1unit", "unknown"] = "unknown"
    norm_decimal: Decimal | None = None
    norm_cents: int | None = None

    if effective_cents is not None:
        if is_rate_lb:
            # 1 lb = 4.5359237 * 100g
            unit_basis = "100g"
            norm_decimal = Decimal(effective_cents) / (LB_TO_GRAMS / Decimal("100"))
            norm_cents = round_cents_decimal(norm_decimal)
            pkg_unit = "g"
            pkg_qty = None
            package_price_cents = None
        elif is_rate_kg:
            # 1 kg = 10 * 100g
            unit_basis = "100g"
            norm_decimal = Decimal(effective_cents) / Decimal("10")
            norm_cents = round_cents_decimal(norm_decimal)
            pkg_unit = "g"
            pkg_qty = None
            package_price_cents = None
        elif is_rate_100g:
            unit_basis = "100g"
            norm_decimal = Decimal(effective_cents)
            norm_cents = effective_cents
            pkg_unit = "g"
            pkg_qty = None
            package_price_cents = None
        elif pkg_qty is not None and pkg_unit is not None and pkg_qty > 0:
            package_price_cents = effective_cents
            if pkg_unit == "g":
                unit_basis = "100g"
                norm_decimal = (Decimal(effective_cents) * Decimal("100")) / Decimal(str(pkg_qty))
                norm_cents = round_cents_decimal(norm_decimal)
            elif pkg_unit == "ml":
                unit_basis = "100ml"
                norm_decimal = (Decimal(effective_cents) * Decimal("100")) / Decimal(str(pkg_qty))
                norm_cents = round_cents_decimal(norm_decimal)
            elif pkg_unit == "count":
                unit_basis = "1unit"
                norm_decimal = Decimal(effective_cents) / Decimal(str(pkg_qty))
                norm_cents = round_cents_decimal(norm_decimal)
        elif re.search(r"(?:^|/|\s)(?:ch|un|ea)\b", post_t):
            pkg_qty = 1.0
            pkg_unit = "count"
            package_price_cents = effective_cents
            unit_basis = "1unit"
            norm_decimal = Decimal(effective_cents)
            norm_cents = effective_cents
        else:
            # No unit/size found -> flag for review unless it's clearly unquantifiable
            package_price_cents = effective_cents

    return {
        "effective_price_cents": effective_cents,
        "price_type": price_type,
        "is_variable_weight_rate": is_variable_weight_rate,
        "package_qty": pkg_qty,
        "package_unit": pkg_unit,
        "package_price_cents": package_price_cents,
        "unit_basis": unit_basis,
        "normalized_cents_per_basis": norm_cents,
        "normalized_decimal_cents_per_basis": f"{norm_decimal:.4f}" if norm_decimal is not None else None,
        "promo_qty": promo_qty,
        "promo_total_cents": promo_total_cents,
        "checkout_price_unknown": checkout_price_unknown,
        **conds,
    }


def _has_word(na: str, *words: str) -> bool:
    return any(re.search(rf"(?<![a-z0-9]){re.escape(w)}(?![a-z0-9])", na) for w in words)


def map_canonical_ingredient(raw_name: str, category_hint: str | None = None) -> tuple[str | None, str, str, str, bool, str]:
    """Map raw bilingual product title to `(canonical_ingredient_id, category_group, prep_state, cut_state, review_required, ambiguity_reason)`."""
    na = strip_accents(raw_name)

    # Reject prepared/breaded/deli ambiguous multi-meat items early or flag for review
    if _has_word(na, "duo", "melange", "trio", "assorti", "assorted") and _has_word(na, "porc", "boeuf", "veau", "pork", "beef", "veal"):
        return None, "protein", "raw", "ground", True, "Mixed-species ground meat blend cannot map to single ingredient"

    if _has_word(
        na,
        "pane", "panee", "panes", "panees", "breaded", "nuggets", "pepite", "pepites",
        "wings", "ailes", "saucisse", "saucisses", "sausage", "bacon", "jambon", "ham",
        "deli", "charcuterie", "cuit", "cuite", "cuits", "cuites", "cooked",
        "marine", "marinee", "marines", "marinees", "marinated",
    ):
        return None, "protein", "processed", "unknown", True, "Processed/cooked/breaded/marinated meat item requires manual mapping"

    # --- POULTRY ---
    if _has_word(na, "poulet", "chicken"):
        if "en conserve" in na or _has_word(na, "canned", "boite"):
            return None, "protein", "canned", "unknown", True, "Canned poultry excluded from raw chicken"
        if _has_word(na, "pilon", "pilons", "drumstick", "drumsticks"):
            return "chicken_drumstick_bone_in_raw", "protein", "raw", "bone_in", False, ""
        if _has_word(na, "haut de cuisse", "hauts de cuisse", "cuisse", "cuisses", "thigh", "thighs"):
            if _has_word(na, "desosse", "desossee", "desosses", "desossees", "boneless"):
                return "chicken_thigh_boneless_skinless_raw", "protein", "raw", "boneless_skinless", False, ""
            return "chicken_drumstick_bone_in_raw", "protein", "raw", "bone_in", True, "Chicken thigh/leg bone status unspecified"
        if _has_word(na, "poitrine", "poitrines", "breast", "breasts"):
            if "avec os" in na or "avec dos" in na or "with back" in na or "bone-in" in na or "bone in" in na:
                return "chicken_breast_bone_in_skin_raw", "protein", "raw", "bone_in", False, ""
            if _has_word(na, "desosse", "desossee", "desosses", "desossees", "boneless", "sans peau", "skinless"):
                return "chicken_breast_boneless_skinless_raw", "protein", "raw", "boneless_skinless", False, ""
            return "chicken_breast_boneless_skinless_raw", "protein", "raw", "unknown", True, "Chicken breast bone-in/boneless not specified"
        if _has_word(na, "entier", "entiere", "whole", "broiler"):
            return "chicken_whole_raw", "protein", "raw", "bone_in", False, ""
        return None, "protein", "raw", "unknown", True, "Ambiguous poultry cut"

    if _has_word(na, "dinde", "dindon", "turkey"):
        if _has_word(na, "poitrine", "breast", "hache", "hachee", "ground"):
            return "turkey_breast_raw", "protein", "raw", "boneless_skinless", False, ""
        return None, "protein", "raw", "unknown", True, "Ambiguous turkey cut"

    # --- BEEF ---
    if _has_word(na, "boeuf", "beef"):
        if _has_word(na, "hache", "hachee", "ground"):
            if any(w in na for w in ("extra maigre", "extra-maigre", "extra lean", "extra-lean")):
                return "ground_beef_extra_lean_raw", "protein", "raw", "ground", False, ""
            if any(w in na for w in ("mi-maigre", "mi maigre", "medium")):
                return "ground_beef_medium_raw", "protein", "raw", "ground", False, ""
            if _has_word(na, "maigre", "lean"):
                return "ground_beef_lean_raw", "protein", "raw", "ground", False, ""
            return "ground_beef_medium_raw", "protein", "raw", "ground", True, "Ground beef lean/medium grade unspecified"
        if _has_word(na, "palette", "cubes", "ragout", "stew", "chuck", "roti", "blade"):
            return "beef_chuck_blade_raw", "protein", "raw", "boneless", False, ""
        return None, "protein", "raw", "unknown", True, "Ambiguous beef cut"

    # --- PORK ---
    if _has_word(na, "porc", "pork"):
        if _has_word(na, "filet", "tenderloin"):
            return "pork_tenderloin_raw", "protein", "raw", "boneless", False, ""
        if _has_word(na, "cotelette", "cotelettes", "chop", "chops", "longe", "loin"):
            return "pork_loin_chop_raw", "protein", "raw", "bone_in", False, ""
        if _has_word(na, "epaule", "shoulder", "picnic", "roti"):
            return "pork_shoulder_raw", "protein", "raw", "bone_in", False, ""
        if _has_word(na, "hache", "ground"):
            return "ground_pork_raw", "protein", "raw", "ground", False, ""
        return None, "protein", "raw", "unknown", True, "Ambiguous pork cut"

    # --- SEAFOOD ---
    if _has_word(na, "saumon", "salmon"):
        if _has_word(na, "fume", "fumee", "smoked"):
            return None, "protein", "smoked", "unknown", True, "Smoked salmon excluded from raw fillet match"
        if _has_word(na, "sockeye", "rouge"):
            return "salmon_sockeye_raw", "protein", "raw", "boneless", False, ""
        return "salmon_atlantic_raw", "protein", "raw", "boneless", False, ""
    if _has_word(na, "morue", "cod"):
        return "cod_fillet_raw", "protein", "raw", "boneless", False, ""
    if _has_word(na, "thon", "tuna") and _has_word(na, "conserve", "eau", "water", "boite", "can", "pale", "light"):
        return "tuna_canned_water", "protein", "canned", "boneless", False, ""
    if _has_word(na, "sardine", "sardines"):
        return "sardines_canned", "protein", "canned", "whole", False, ""
    if _has_word(na, "crevette", "crevettes", "shrimp"):
        return "shrimp_raw", "protein", "raw", "whole", False, ""

    # --- EGGS & PLANT PROTEIN ---
    if _has_word(na, "oeuf", "oeufs", "egg", "eggs") and not _has_word(na, "pate", "pates", "nouille", "nouilles", "noodle", "noodles", "chocolat", "chocolate", "maracas", "liquide", "liquides", "blancs d'oeufs"):
        return "eggs_whole_raw", "protein", "raw", "whole", False, ""
    if _has_word(na, "tofu"):
        return "tofu_firm", "protein", "ready_to_cook", "whole", False, ""

    # --- DAIRY ---
    if any(w in na for w in ("beurre d'arachide", "peanut butter")):
        return "peanut_butter", "grain_staple", "ready_to_eat", "whole", False, ""
    if _has_word(na, "beurre", "butter") and not _has_word(na, "arachide", "arachides", "peanut", "amande", "amandes", "almond", "croissant", "biscuit"):
        if any(w in na for w in ("non sale", "unsalted", "sans sel")):
            return "butter_unsalted", "dairy", "ready_to_eat", "whole", False, ""
        return "butter_salted", "dairy", "ready_to_eat", "whole", False, ""
    if _has_word(na, "lait", "milk") and not _has_word(na, "chocolat", "chocolate", "coco", "amande", "soya", "avoine", "evapore", "condense"):
        if "3.25" in na or "3,25" in na or _has_word(na, "entier", "whole", "homogenise"):
            return "milk_whole", "dairy", "liquid", "whole", False, ""
        if _has_word(na, "ecreme", "skim"):
            return "milk_skim", "dairy", "liquid", "whole", False, ""
        return "milk_2pct", "dairy", "liquid", "whole", False, ""
    if _has_word(na, "yogourt", "yogurt"):
        if _has_word(na, "grec", "greek"):
            if "0%" in na or "0 %" in na or "sans gras" in na or "fat free" in na:
                return "greek_yogurt_plain_0pct", "dairy", "ready_to_eat", "whole", False, ""
            return "greek_yogurt_plain_2pct", "dairy", "ready_to_eat", "whole", False, ""
        return "yogurt_plain_2pct", "dairy", "ready_to_eat", "whole", False, ""
    if _has_word(na, "fromage", "cheese", "cheddar", "mozzarella", "cottage"):
        if _has_word(na, "cottage"):
            return "cottage_cheese_1pct", "dairy", "ready_to_eat", "whole", False, ""
        if "a la creme" in na or "cream cheese" in na:
            return "cream_cheese", "dairy", "ready_to_eat", "whole", False, ""
        if _has_word(na, "mozzarella"):
            return "mozzarella_cheese", "dairy", "ready_to_eat", "whole", False, ""
        if _has_word(na, "cheddar", "brique", "block"):
            return "cheddar_cheese", "dairy", "ready_to_eat", "whole", False, ""
        return None, "dairy", "ready_to_eat", "unknown", True, "Cheese variety unspecified (cheddar/mozzarella/specialty)"

    # --- GRAINS, BREAD, LEGUMES, OILS ---
    if _has_word(na, "riz", "rice") and not _has_word(na, "craquelin", "galette", "cake", "vinegar", "vinaigre"):
        if _has_word(na, "cuit", "cooked", "micro-ondes", "minute"):
            return None, "grain_staple", "cooked", "whole", True, "Pre-cooked rice excluded from dry rice match"
        if _has_word(na, "brun", "brown"):
            return "brown_rice_dry", "grain_staple", "dry", "whole", False, ""
        return "white_rice_dry", "grain_staple", "dry", "whole", False, ""
    if _has_word(na, "pate", "pates", "spaghetti", "penne", "macaroni", "fusilli", "rigatoni", "linguine", "pasta") and not _has_word(na, "sauce", "lasagne", "surgelee", "frozen", "tomate"):
        if "ble entier" in na or "whole wheat" in na:
            return "pasta_whole_wheat_dry", "grain_staple", "dry", "whole", False, ""
        return "pasta_dry", "grain_staple", "dry", "whole", False, ""
    if _has_word(na, "avoine", "gruau", "oats", "oatmeal"):
        return "rolled_oats_dry", "grain_staple", "dry", "whole", False, ""
    if _has_word(na, "quinoa"):
        return "quinoa_dry", "grain_staple", "dry", "whole", False, ""
    if _has_word(na, "pain", "bread") and not _has_word(na, "chapelure", "breadcrumbs"):
        if "ble entier" in na or "whole wheat" in na or "multigrain" in na:
            return "whole_wheat_bread", "grain_staple", "ready_to_eat", "whole", False, ""
        return "white_bread", "grain_staple", "ready_to_eat", "whole", False, ""
    if _has_word(na, "tortilla", "tortillas"):
        return "tortilla_whole_wheat", "grain_staple", "ready_to_eat", "whole", False, ""
    if _has_word(na, "lentille", "lentilles", "lentil", "lentils"):
        return "lentils_dry", "grain_staple", "dry", "whole", False, ""
    if "pois chiche" in na or "pois chiches" in na or _has_word(na, "chickpea", "chickpeas"):
        if _has_word(na, "conserve", "boite", "can", "canned"):
            return "chickpeas_canned_drained", "grain_staple", "canned", "whole", False, ""
        return "chickpeas_dry", "grain_staple", "dry", "whole", False, ""
    if "haricots noir" in na or "black bean" in na or "black beans" in na:
        return "black_beans_dry", "grain_staple", "dry", "whole", False, ""
    if "haricots rouge" in na or "kidney bean" in na or "kidney beans" in na:
        return "kidney_beans_canned_drained", "grain_staple", "canned", "whole", False, ""
    if "huile d'olive" in na or "olive oil" in na:
        return "olive_oil", "grain_staple", "liquid", "whole", False, ""
    if "huile de canola" in na or "canola oil" in na:
        return "canola_oil", "grain_staple", "liquid", "whole", False, ""

    # --- PRODUCE ---
    if _has_word(na, "brocoli", "brocolis", "broccoli"):
        return "broccoli_raw", "produce", "raw", "whole", False, ""
    if "chou-fleur" in na or "cauliflower" in na:
        return "cauliflower_raw", "produce", "raw", "whole", False, ""
    if _has_word(na, "chou", "cabbage") and "fleur" not in na and "bruxelles" not in na:
        return "cabbage_raw", "produce", "raw", "whole", False, ""
    if ("pomme de terre" in na or "pommes de terre" in na or _has_word(na, "patate", "patates", "potato", "potatoes")) and "douce" not in na and "sweet" not in na:
        return "potatoes_raw", "produce", "raw", "whole", False, ""
    if "patate douce" in na or "sweet potato" in na:
        return "sweet_potato_raw", "produce", "raw", "whole", False, ""
    if _has_word(na, "pomme", "pommes", "apple", "apples") and not _has_word(
        na, "jus", "juice", "compote", "puree", "sauce", "tarte", "pie", "terre", "caramel", "fleur", "fleurs", "dessert", "gateau", "cidre", "cider", "vinaigre"
    ):
        return "apples_raw", "produce", "raw", "whole", False, ""
    if _has_word(na, "banane", "bananes", "banana", "bananas") and not _has_word(na, "piment", "plantain", "plantains", "boisson", "beverage", "drink"):
        return "bananas_raw", "produce", "raw", "whole", False, ""
    if _has_word(na, "clementine", "clementines", "mandarine", "mandarines"):
        return "clementines_raw", "produce", "raw", "whole", False, ""
    if _has_word(na, "orange", "oranges") and not _has_word(na, "jus", "juice", "poivron", "pepper"):
        return "oranges_raw", "produce", "raw", "whole", False, ""
    if _has_word(na, "poire", "poires", "pear", "pears"):
        return "pears_raw", "produce", "raw", "whole", False, ""
    if _has_word(na, "fraise", "fraises", "strawberry", "strawberries"):
        return "strawberries_raw", "produce", "raw", "whole", False, ""
    if _has_word(na, "bleuet", "bleuets", "blueberry", "blueberries"):
        return "blueberries_raw", "produce", "raw", "whole", False, ""
    if _has_word(na, "avocat", "avocats", "avocado", "avocados"):
        return "avocado_raw", "produce", "raw", "whole", False, ""
    if _has_word(na, "carotte", "carottes", "carrot", "carrots"):
        return "carrots_raw", "produce", "raw", "whole", False, ""
    if _has_word(na, "oignon", "oignons", "onion", "onions") and not _has_word(na, "vert", "verts", "green"):
        return "yellow_onion_raw", "produce", "raw", "whole", False, ""
    if _has_word(na, "ail", "garlic") and not _has_word(na, "poudre", "pain", "miel"):
        return "garlic_raw", "produce", "raw", "whole", False, ""
    if "pate de tomate" in na or "tomato paste" in na:
        return "tomato_paste_canned", "grain_staple", "canned", "whole", False, ""
    if any(w in na for w in ("sauce tomate", "tomato sauce", "tomates broyees", "tomates en des", "diced tomato")):
        return "tomato_sauce_canned", "grain_staple", "canned", "whole", False, ""
    if _has_word(na, "tomate", "tomates", "tomato", "tomatoes"):
        return "tomatoes_raw", "produce", "raw", "whole", False, ""
    if _has_word(na, "concombre", "concombres", "cucumber", "cucumbers"):
        return "english_cucumber_raw", "produce", "raw", "whole", False, ""
    if _has_word(na, "romaine"):
        return "romaine_lettuce_raw", "produce", "raw", "whole", False, ""
    if _has_word(na, "iceberg") or (_has_word(na, "laitue", "lettuce") and "romaine" not in na):
        return "iceberg_lettuce_raw", "produce", "raw", "whole", False, ""
    if _has_word(na, "epinard", "epinards", "spinach"):
        return "spinach_raw", "produce", "raw", "whole", False, ""
    if _has_word(na, "poivron", "poivrons") or "bell pepper" in na or "sweet pepper" in na:
        return "bell_pepper_red_raw", "produce", "raw", "whole", False, ""
    if _has_word(na, "courgette", "courgettes", "zucchini"):
        return "zucchini_raw", "produce", "raw", "whole", False, ""
    if _has_word(na, "celeri", "celery"):
        return "celery_raw", "produce", "raw", "whole", False, ""
    if _has_word(na, "champignon", "champignons", "mushroom", "mushrooms"):
        return "mushrooms_raw", "produce", "raw", "whole", False, ""
    if "pois vert" in na or "pois verts" in na or "green peas" in na:
        return "frozen_peas", "produce", "frozen", "whole", False, ""

    return None, "other", "unknown", "unknown", True, "Unrecognized ingredient description"


def build_sku_key(
    canonical_ingredient_id: str | None,
    brand: str | None,
    variety: str | None,
    cut_state: str,
    package_qty: float | None,
    package_unit: str | None,
    is_variable_weight_rate: bool,
    upc: str | None,
) -> str:
    if upc:
        return f"upc:{upc}"
    parts = [
        canonical_ingredient_id or "unmapped",
        strip_accents(brand or "generic").replace(" ", "_"),
        strip_accents(variety or "std").replace(" ", "_"),
        cut_state,
        "var_rate" if is_variable_weight_rate else f"{int(round(package_qty)) if package_qty else 'unk'}{package_unit or ''}",
    ]
    return "|".join(parts)


def build_observation_key(
    snapshot_week: str,
    source_name: str,
    branch_id: str | None,
    location_scope: str,
    source_item_id: str,
    price_type: str,
) -> str:
    raw = f"{snapshot_week}|{source_name}|{branch_id or location_scope}|{source_item_id}|{price_type}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]


def convert_quantity_explicit(
    ingredient_id: str,
    qty: float,
    from_unit: Literal["g", "ml", "count"],
    to_unit: Literal["g", "ml", "count"],
    nutrients: dict[str, NutrientEntry],
) -> float | None:
    """Convert across dimensions ONLY when an explicit ingredient-specific factor exists in nutrients.csv."""
    if from_unit == to_unit:
        return qty
    entry = nutrients.get(ingredient_id)
    if entry is None:
        return None

    # Convert `from_unit` -> grams first, then grams -> `to_unit`
    grams: float | None = None
    if from_unit == "g":
        grams = qty
    elif from_unit == "ml":
        if entry.grams_per_100ml is not None:
            grams = qty * (entry.grams_per_100ml / 100.0)
    elif from_unit == "count":
        if entry.grams_per_unit is not None:
            grams = qty * entry.grams_per_unit

    if grams is None:
        return None
    if to_unit == "g":
        return grams
    if to_unit == "ml":
        if entry.grams_per_100ml is not None and entry.grams_per_100ml > 0:
            return grams / (entry.grams_per_100ml / 100.0)
        return None
    if to_unit == "count":
        if entry.grams_per_unit is not None and entry.grams_per_unit > 0:
            return grams / entry.grams_per_unit
        return None
    return None


def normalize_offer(
    raw: RawOffer,
    snapshot_week: str,
) -> NormalizedOffer:
    """Normalize a RawOffer into a canonicalized, unit-priced NormalizedOffer."""
    excluded = is_non_food(raw.raw_name, raw.category_hint, raw.merchant_name)
    brand, is_priv = extract_brand(raw.raw_name, raw.brand)
    variety = extract_variety(raw.raw_name)

    if excluded:
        canon_id = None
        cat_group: Literal["protein", "produce", "dairy", "grain_staple", "other", "excluded_non_food"] = "excluded_non_food"
        prep_state = "non_food"
        cut_state = "non_food"
        review_req = False
        ambig_reason = "Excluded non-food/pet/household/pharmacy item"
    else:
        canon_id, cat_group, prep_state, cut_state, review_req, ambig_reason = map_canonical_ingredient(
            raw.raw_name, raw.category_hint
        )

    parsed_price = parse_price_rate_and_promo(raw)
    pkg_unit = parsed_price["package_unit"]
    dim: Literal["mass", "volume", "count", "unknown"] = (
        "mass" if pkg_unit == "g" else "volume" if pkg_unit == "ml" else "count" if pkg_unit == "count" else "unknown"
    )

    # Flag unquantified or ambiguous promotions for review
    if not excluded and parsed_price["checkout_price_unknown"]:
        review_req = True
        ambig_reason = (ambig_reason + "; " if ambig_reason else "") + "Discount-only offer without base/checkout price (checkout price unknown)"
    elif not excluded and parsed_price["normalized_cents_per_basis"] is None:
        review_req = True
        ambig_reason = ambig_reason or "Missing package size or unit rate"
    if not excluded and parsed_price["promo_ambiguous"] and not parsed_price["checkout_price_unknown"]:
        review_req = True
        ambig_reason = (ambig_reason + "; " if ambig_reason else "") + "Ambiguous promotion excluded from automatic savings"

    sku_key = build_sku_key(
        canonical_ingredient_id=canon_id,
        brand=brand,
        variety=variety,
        cut_state=cut_state,
        package_qty=parsed_price["package_qty"],
        package_unit=pkg_unit,
        is_variable_weight_rate=bool(parsed_price["is_variable_weight_rate"]),
        upc=raw.upc,
    )
    obs_key = build_observation_key(
        snapshot_week=snapshot_week,
        source_name=raw.source_name,
        branch_id=raw.branch_id,
        location_scope=raw.location_scope,
        source_item_id=raw.source_item_id,
        price_type=str(parsed_price["price_type"]),
    )

    return NormalizedOffer(
        observation_key=obs_key,
        snapshot_week=snapshot_week,
        source_name=raw.source_name,
        adapter=raw.adapter,
        source_mode=raw.source_mode,
        source_item_id=raw.source_item_id,
        banner=raw.merchant_name,
        branch_id=raw.branch_id,
        branch_name=raw.branch_name,
        location_scope=raw.location_scope,
        branch_eligibility_verified=raw.branch_eligibility_verified,
        raw_name=clean_space(raw.raw_name),
        brand=brand,
        upc=raw.upc,
        variety=variety,
        canonical_ingredient_id=canon_id,
        category_group=cat_group,  # type: ignore[arg-type]
        sku_key=sku_key,
        prep_state=prep_state,
        cut_state=cut_state,
        dimension=dim,
        package_qty=parsed_price["package_qty"],  # type: ignore[arg-type]
        package_unit=pkg_unit,  # type: ignore[arg-type]
        is_variable_weight_rate=bool(parsed_price["is_variable_weight_rate"]),
        package_price_cents=parsed_price["package_price_cents"],  # type: ignore[arg-type]
        regular_price_cents=raw.regular_price_cents,
        promo_price_cents=raw.promo_price_cents,
        loyalty_price_cents=raw.loyalty_price_cents,
        loyalty_program=raw.loyalty_program,
        effective_price_cents=parsed_price["effective_price_cents"],  # type: ignore[arg-type]
        price_type=parsed_price["price_type"],  # type: ignore[arg-type]
        unit_basis=parsed_price["unit_basis"],  # type: ignore[arg-type]
        normalized_cents_per_basis=parsed_price["normalized_cents_per_basis"],  # type: ignore[arg-type]
        normalized_decimal_cents_per_basis=parsed_price["normalized_decimal_cents_per_basis"],  # type: ignore[arg-type]
        min_purchase_qty=int(parsed_price["min_purchase_qty"]),  # type: ignore[arg-type]
        quantity_limit=parsed_price["quantity_limit"],  # type: ignore[arg-type]
        promo_qty=parsed_price["promo_qty"],  # type: ignore[arg-type]
        promo_total_cents=parsed_price["promo_total_cents"],  # type: ignore[arg-type]
        promo_ambiguous=bool(parsed_price["promo_ambiguous"]),
        checkout_price_unknown=bool(parsed_price["checkout_price_unknown"]),
        membership_required=parsed_price["membership_required"],  # type: ignore[arg-type]
        is_private_label=is_priv,
        excluded_non_food=excluded,
        review_required=review_req,
        ambiguity_reason=ambig_reason,
        offer_conditions=raw.offer_conditions,
        matched_queries=sorted(set(raw.matched_queries)),
        valid_from=raw.valid_from,
        valid_to=raw.valid_to,
        observed_at=raw.observed_at,
        source_url=raw.source_url,
        allergen_evidence_complete=raw.allergen_evidence_complete,
        is_baseline_estimate=raw.is_baseline_estimate,
        raw_payload=raw.raw_payload,
    )
