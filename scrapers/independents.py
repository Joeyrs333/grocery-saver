"""Independent store adapters (Supermarché PA, Fruiterie 440) and manual CSV baselines loader."""

from __future__ import annotations

import csv
import re
from datetime import date, datetime, time, timezone
from decimal import Decimal
from pathlib import Path
from urllib.parse import urljoin

from bs4 import BeautifulSoup

from core.models import (
    BranchConfig,
    RawOffer,
    SourceRunRecord,
    get_timezone,
    round_decimal_to_cents,
)
from core.normalizer import strip_accents
from scrapers.http import PoliteHttpClient


PA_BASE_URL = "https://www.supermarchepa.com"
PA_SPECIALS_INDEX = "https://www.supermarchepa.com/pages/speciaux-de-la-semaine"
FRUITERIE_440_URL = "https://www.fruiterie440.com/"

FR_MONTHS = {
    "janvier": 1,
    "jan": 1,
    "janv": 1,
    "fevrier": 2,
    "fev": 2,
    "mars": 3,
    "mar": 3,
    "avril": 4,
    "avr": 4,
    "mai": 5,
    "juin": 6,
    "juillet": 7,
    "juil": 7,
    "aout": 8,
    "septembre": 9,
    "sept": 9,
    "octobre": 10,
    "oct": 10,
    "novembre": 11,
    "nov": 11,
    "decembre": 12,
    "dec": 12,
}

EN_MONTHS = {
    "january": 1,
    "february": 2,
    "march": 3,
    "april": 4,
    "may": 5,
    "june": 6,
    "july": 7,
    "august": 8,
    "september": 9,
    "october": 10,
    "november": 11,
    "december": 12,
}


def _to_utc_range(start_d: date, end_d: date, tz_name: str = "America/Toronto") -> tuple[datetime, datetime]:
    tz = get_timezone(tz_name)
    start_dt = datetime.combine(start_d, time.min, tzinfo=tz).astimezone(timezone.utc)
    end_dt = datetime.combine(end_d, time.max.replace(microsecond=0), tzinfo=tz).astimezone(timezone.utc)
    return start_dt, end_dt


def parse_french_date_range(text: str, default_year: int | None = None) -> tuple[date | None, date | None]:
    """Parse French date ranges like `'Du lundi 07 au jeudi 10 décembre 2026'` or `'28 décembre 2026 au 03 janvier 2027'`."""
    na = strip_accents(text)
    months_pattern = "|".join(sorted(FR_MONTHS.keys(), key=len, reverse=True))
    # Case 1: full month & year on both sides
    m_two = re.search(
        rf"(\d{{1,2}})\s+({months_pattern})\.?\s+(\d{{4}})\s+(?:au|a|-)\s+(?:[a-z]+\s+)?(\d{{1,2}})\s+({months_pattern})\.?\s+(\d{{4}})",
        na,
    )
    if m_two:
        d1, mon1, y1, d2, mon2, y2 = m_two.groups()
        return date(int(y1), FR_MONTHS[mon1], int(d1)), date(int(y2), FR_MONTHS[mon2], int(d2))

    # Case 2: month on start & month+year on end
    m_mid = re.search(
        rf"(\d{{1,2}})\s+({months_pattern})\.?\s+(?:au|a|-)\s+(?:[a-z]+\s+)?(\d{{1,2}})\s+({months_pattern})\.?\s+(\d{{4}})",
        na,
    )
    if m_mid:
        d1, mon1, d2, mon2, y2 = m_mid.groups()
        m1_i, m2_i, y2_i = FR_MONTHS[mon1], FR_MONTHS[mon2], int(y2)
        y1_i = y2_i - 1 if m1_i > m2_i else y2_i
        return date(y1_i, m1_i, int(d1)), date(y2_i, m2_i, int(d2))

    # Case 3: single month+year at end: e.g. `Du lundi 07 au jeudi 10 décembre 2026`
    m_one = re.search(
        rf"(\d{{1,2}})\s+(?:au|a|-)\s+(?:[a-z]+\s+)?(\d{{1,2}})\s+({months_pattern})\.?\s+(\d{{4}})",
        na,
    )
    if m_one:
        d1, d2, mon, yr = m_one.groups()
        m_i, y_i = FR_MONTHS[mon], int(yr)
        return date(y_i, m_i, int(d1)), date(y_i, m_i, int(d2))

    # Case 4: PA slug like `specials-december-7-2026`
    en_pattern = "|".join(EN_MONTHS.keys())
    m_slug = re.search(rf"({en_pattern})-(\d{{1,2}})-(\d{{4}})", na)
    if m_slug:
        mon, d1, yr = m_slug.groups()
        start_d = date(int(yr), EN_MONTHS[mon], int(d1))
        from datetime import timedelta

        return start_d, start_d + timedelta(days=6)

    return None, None


def parse_pa_flyer_page(html: str) -> tuple[str | None, date | None, date | None]:
    """Extract active collection URL and actual start/end dates from `/pages/speciaux-de-la-semaine`."""
    soup = BeautifulSoup(html, "html.parser")
    active_href: str | None = None
    for a in soup.find_all("a", href=True):
        href = a["href"]
        if "/collections/specials-" in href:
            active_href = href
            break

    # Extract calendar strip like: Déc 2026 | Lun | 7 ... Déc 2026 | Dim | 13
    text = " ".join(soup.stripped_strings)
    na = strip_accents(text)
    months_pattern = "|".join(sorted(FR_MONTHS.keys(), key=len, reverse=True))
    cal_matches = re.findall(
        rf"({months_pattern})\.?\s+(\d{{4}})\s+(?:lun|mar|mer|jeu|ven|sam|dim)\s+(\d{{1,2}})\b",
        na,
    )
    if cal_matches:
        parsed_dates = [date(int(y), FR_MONTHS[m], int(d)) for m, y, d in cal_matches]
        return active_href, min(parsed_dates), max(parsed_dates)

    if active_href:
        s_d, e_d = parse_french_date_range(active_href)
        return active_href, s_d, e_d
    return active_href, None, None


def parse_pa_collection_html(
    html: str,
    branch: BranchConfig,
    *,
    valid_from: datetime | None,
    valid_to: datetime | None,
    source_url: str,
    observed_at: datetime,
    source_mode: str = "live",
) -> tuple[list[RawOffer], list[str]]:
    """Parse Supermarché PA collection HTML cards and pagination links."""
    soup = BeautifulSoup(html, "html.parser")
    offers: list[RawOffer] = []

    for item in soup.select(".product-grid-holder .item"):
        title_el = item.select_one(".grid-title")
        if not title_el:
            continue
        title = title_el.get_text(" ", strip=True)
        vendor_el = item.select_one(".grid-vendor")
        brand = vendor_el.get_text(" ", strip=True) if vendor_el else None
        if brand == "":
            brand = None
        tag_el = item.select_one(".grid-tag")
        tag = tag_el.get_text(" ", strip=True) if tag_el else ""
        desc_el = item.select_one(".grid-desc")
        desc_txt = desc_el.get_text(" ", strip=True) if desc_el else ""
        link_el = item.find("a", href=True)
        item_url = urljoin(PA_BASE_URL, link_el["href"]) if link_el else source_url

        opt = item.select_one("select.grid-product-select option")
        form_el = item.select_one("form[data-product-id]")
        prod_id = form_el.get("data-product-id") if form_el else None
        if not prod_id and opt:
            prod_id = opt.get("value")
        if not prod_id:
            continue

        if opt and opt.get("aria-excluded") and opt.get("aria-excluded") != "included":
            # Respect excluded branch/tag marker if set
            continue

        pkg_price_raw = opt.get("aria-package-price") if opt else None
        price_raw = opt.get("aria-price") if opt else None
        price_lbs_raw = opt.get("aria-price-lbs") if opt else None
        weight_raw = opt.get("aria-weight") if opt else None

        pkg_cents = round_decimal_to_cents(pkg_price_raw) if pkg_price_raw and float(pkg_price_raw) > 0 else None
        aria_price_cents = round_decimal_to_cents(price_raw) if price_raw and float(price_raw) > 0 else None
        weight_g = int(float(weight_raw)) if weight_raw and float(weight_raw) > 0 else 0

        post_price_text = None
        cur_cents = pkg_cents if pkg_cents is not None else aria_price_cents
        if weight_g > 0 and pkg_cents is not None:
            # Explicit approximate fixed pack (e.g. pqt approx. 165g -> $4.93, or 1000g -> $13.21)
            raw_desc = f"{tag} {desc_txt} {weight_g}g".strip()
        elif "par unité" in desc_txt.lower() or "par unite" in desc_txt.lower():
            post_price_text = "ch"
            cur_cents = aria_price_cents
            raw_desc = f"{tag} {desc_txt}".strip()
        elif price_lbs_raw and float(price_lbs_raw) > 0 and weight_g == 0 and re.search(r"(?:par\s*lb|/\s*lb|\blb\b)", desc_txt, flags=re.I):
            cur_cents = round_decimal_to_cents(price_lbs_raw)
            post_price_text = "/lb"
            raw_desc = f"{tag} {desc_txt} ${price_lbs_raw}/lb".strip()
        else:
            cur_cents = aria_price_cents
            raw_desc = f"{tag} {desc_txt}".strip()

        offers.append(
            RawOffer(
                source_name=f"supermarche_pa:{branch.branch_id}",
                adapter="supermarche_pa",
                source_mode=source_mode,  # type: ignore[arg-type]
                source_item_id=str(prod_id),
                merchant_name="Supermarché PA",
                branch_id=branch.branch_id,
                branch_name=branch.name,
                location_scope="banner_chain:pa_qc",
                branch_eligibility_verified=True,
                raw_name=f"{title} {desc_txt}".strip(),
                brand=brand,
                current_price_cents=cur_cents,
                promo_price_cents=cur_cents,
                post_price_text=post_price_text,
                sale_story=tag or "Circulaire hebdomadaire",
                raw_description_weight=raw_desc,
                valid_from=valid_from,
                valid_to=valid_to,
                observed_at=observed_at,
                source_url=item_url,
                raw_payload={
                    "pa_package_price_cents": pkg_cents,
                    "pa_weight_g": weight_g,
                    "aria_price": price_raw,
                    "aria_price_lbs": price_lbs_raw,
                },
            )
        )

    next_urls: list[str] = []
    for a in soup.select(".pagination a[href], nav.pagination a[href], a[href*='page=']"):
        href = a.get("href")
        if href:
            full = urljoin(PA_BASE_URL, href)
            if full not in next_urls:
                next_urls.append(full)
    return offers, next_urls


class SupermarchePAAdapter:
    adapter_name = "supermarche_pa"
    banner = "Supermarché PA"
    live_status = "live_verified"

    async def fetch_branch_specials(
        self,
        branch: BranchConfig,
        client: PoliteHttpClient,
        *,
        observed_at: datetime | None = None,
        max_pages: int = 6,
    ) -> tuple[list[RawOffer], SourceRunRecord]:
        now = observed_at or datetime.now(timezone.utc)
        res_idx = await client.get(PA_SPECIALS_INDEX)
        if res_idx.error:
            return [], SourceRunRecord(
                source_name=f"supermarche_pa:{branch.branch_id}",
                adapter=self.adapter_name,
                live_status=self.live_status,
                status="blocked" if res_idx.blocked else "failed",
                error_message=res_idx.error,
                fetched_at=now,
            )

        active_href, start_d, end_d = parse_pa_flyer_page(res_idx.text)
        if not active_href:
            return [], SourceRunRecord(
                source_name=f"supermarche_pa:{branch.branch_id}",
                adapter=self.adapter_name,
                live_status=self.live_status,
                status="failed",
                error_message="Could not locate active Supermarché PA specials collection link",
                fetched_at=now,
            )

        coll_url = urljoin(PA_BASE_URL, active_href)
        if "view=fr" not in coll_url:
            sep = "&" if "?" in coll_url else "?"
            coll_url = f"{coll_url}{sep}view=fr"

        vf, vt = _to_utc_range(start_d, end_d) if (start_d and end_d) else (None, None)
        visited: set[str] = set()
        queue: list[str] = [coll_url]
        all_offers: list[RawOffer] = []
        errors: list[str] = []

        while queue and len(visited) < max_pages:
            page_url = queue.pop(0)
            if page_url in visited:
                continue
            visited.add(page_url)
            res_p = await client.get(page_url)
            if res_p.error:
                errors.append(f"{page_url}: {res_p.error}")
                continue
            page_offers, more_urls = parse_pa_collection_html(
                res_p.text,
                branch,
                valid_from=vf,
                valid_to=vt,
                source_url=res_p.final_url,
                observed_at=now,
                source_mode="live",
            )
            all_offers.extend(page_offers)
            for u in more_urls:
                if u not in visited and u not in queue:
                    queue.append(u)

        # Deduplicate by source_item_id across pagination
        by_id = {o.source_item_id: o for o in all_offers}
        deduped = list(by_id.values())
        status = "partial" if errors and deduped else "failed" if errors else "success" if deduped else "zero_result"
        return deduped, SourceRunRecord(
            source_name=f"supermarche_pa:{branch.branch_id}",
            adapter=self.adapter_name,
            live_status=self.live_status,
            status=status,  # type: ignore[arg-type]
            items_raw=len(all_offers),
            items_kept=len(deduped),
            error_message="; ".join(errors),
            fetched_at=now,
        )

    def load_fixture(
        self,
        index_html_path: str | Path,
        collection_html_path: str | Path,
        branch: BranchConfig,
        *,
        observed_at: datetime | None = None,
    ) -> tuple[list[RawOffer], SourceRunRecord]:
        now = observed_at or datetime.now(timezone.utc)
        idx_html = Path(index_html_path).read_text(encoding="utf-8")
        coll_html = Path(collection_html_path).read_text(encoding="utf-8")
        _, start_d, end_d = parse_pa_flyer_page(idx_html)
        vf, vt = _to_utc_range(start_d, end_d) if (start_d and end_d) else (None, None)
        offers, _ = parse_pa_collection_html(
            coll_html,
            branch,
            valid_from=vf,
            valid_to=vt,
            source_url=f"fixture://{Path(collection_html_path).name}",
            observed_at=now,
            source_mode="fixture",
        )
        return offers, SourceRunRecord(
            source_name=f"supermarche_pa:{branch.branch_id}",
            adapter=self.adapter_name,
            live_status="fixture_only",
            status="success" if offers else "zero_result",
            items_raw=len(offers),
            items_kept=len(offers),
            fetched_at=now,
        )


def _parse_fruiterie440_price(raw_price_text: str) -> tuple[int | None, str | None]:
    """Parse Fruiterie 440 price block like `',99 ¢ ch'`, `'99 ¢ lb'`, `'1,49 $ lb'`, `'1,99 $ ch'`."""
    txt = re.sub(r"\s+", " ", raw_price_text).strip()
    m = re.search(r"([.,]?\d+(?:[.,]\d+)?)\s*(¢|\$)\s*(lb|kg|ch|un)?", txt, flags=re.I)
    if not m:
        return None, None
    num_s, sym, unit = m.groups()
    unit_norm = unit.lower() if unit else None
    if sym == "¢":
        num_clean = num_s.lstrip(".,")
        cents = int(num_clean) if num_clean.isdigit() else round_decimal_to_cents(num_s.replace(",", "."))
    else:
        cents = round_decimal_to_cents(num_s.replace(",", "."))
    return cents, unit_norm


def parse_fruiterie440_html(
    html: str,
    branch: BranchConfig,
    *,
    source_url: str = FRUITERIE_440_URL,
    observed_at: datetime,
    source_mode: str = "live",
) -> tuple[list[RawOffer], list[str]]:
    """Parse Fruiterie 440 server-rendered specials HTML, preserving section validity dates and listed branches."""
    soup = BeautifulSoup(html, "html.parser")
    page_text_na = strip_accents(" ".join(soup.stripped_strings))
    listed_branches = []
    for cand in ("greenfield park", "terrebonne", "quebec"):
        if cand in page_text_na:
            listed_branches.append(cand)

    # Check whether the configured branch corresponds to one of Fruiterie 440's active listed branches
    branch_match = any(
        b in strip_accents(f"{branch.name} {branch.address} {branch.branch_id}")
        for b in listed_branches
    )
    if not branch_match:
        return [], listed_branches

    super_range: tuple[datetime, datetime] | None = None
    weekly_range: tuple[datetime, datetime] | None = None
    seen_cards = False
    # Fallback overall week banner if present
    week_match = re.search(r"semaine\s+du\s+(\d{1,2}\s+[a-z]+\s+\d{4})", page_text_na)
    offers: list[RawOffer] = []

    for idx, el in enumerate(soup.select(".invertedtitle, .speciauxborderred, .speciauxborder")):
        classes = el.get("class") or []
        if "invertedtitle" in classes:
            banner_text = el.get_text(" ", strip=True)
            s_d, e_d = parse_french_date_range(banner_text)
            if s_d and e_d:
                rng = _to_utc_range(s_d, e_d)
                if not seen_cards:
                    if super_range is None:
                        super_range = rng
                    weekly_range = rng
                else:
                    weekly_range = rng
            continue

        seen_cards = True
        active_range = super_range if ("speciauxborderred" in classes and super_range is not None) else weekly_range
        current_vf, current_vt = active_range if active_range else (None, None)

        # Product card
        titles = [h.get_text(" ", strip=True) for h in el.select("h2.mk-fancy-title")]
        price_el = el.select_one(".specialprice")
        if not price_el or not titles:
            continue

        # Filter out "SUPER SPÉCIAL cette semaine" header and kg helper subline
        product_lines: list[str] = []
        extra_lines: list[str] = []
        for t in titles:
            tl = t.lower()
            if "super spécial" in tl or "super special" in tl:
                continue
            if re.search(r"\d+[.,]\d+\s*\$\s*/?\s*kg\b", tl):
                extra_lines.append(t)
            else:
                product_lines.append(t)

        if not product_lines:
            continue
        raw_title = " ".join(product_lines)
        # Strip origin prefix like `PR: Canada` or `Pr: Québec` from canonical matching text while keeping in raw_description
        clean_name = re.sub(r"\bPR\s*:\s*[A-Za-zÀ-ÿ]+", "", raw_title, flags=re.I).strip()
        extra_pack_text = " ".join(
            p.get_text(" ", strip=True) for p in el.select("p, .mk-text-block, .wpb_text_column")
        ).strip()
        # Also include any leftover headings like `Paquet de 6`
        all_text = " ".join(el.stripped_strings)
        m_pkt = re.search(r"\bpaquet\s+de\s+\d+\b", all_text, flags=re.I)
        pkt_note = m_pkt.group(0) if m_pkt else ""

        cents, unit_tok = _parse_fruiterie440_price(price_el.get_text(" ", strip=True))
        if cents is None:
            continue
        post_t = f"/{unit_tok}" if unit_tok in ("lb", "kg") else ("ch" if unit_tok in ("ch", "un") else None)
        full_name = clean_name if (not pkt_note or pkt_note.lower() in clean_name.lower()) else f"{clean_name} {pkt_note}".strip()
        desc_weight = " ".join(x for x in [price_el.get_text(" ", strip=True), *extra_lines, pkt_note, extra_pack_text] if x)

        offers.append(
            RawOffer(
                source_name=f"fruiterie_440:{branch.branch_id}",
                adapter="fruiterie_440",
                source_mode=source_mode,  # type: ignore[arg-type]
                source_item_id=f"f440-{idx}-{strip_accents(clean_name)[:24].replace(' ', '_')}",
                merchant_name="Fruiterie 440",
                branch_id=branch.branch_id,
                branch_name=branch.name,
                location_scope=f"branch:{branch.branch_id}",
                branch_eligibility_verified=True,
                raw_name=full_name,
                current_price_cents=cents,
                promo_price_cents=cents,
                post_price_text=post_t,
                sale_story="Super spécial" if "speciauxborderred" in classes else "Spécial hebdomadaire",
                raw_description_weight=desc_weight,
                valid_from=current_vf,
                valid_to=current_vt,
                observed_at=observed_at,
                source_url=source_url,
                raw_payload={"listed_branches": listed_branches, "week_hint": week_match.group(1) if week_match else ""},
            )
        )

    return offers, listed_branches


class Fruiterie440Adapter:
    adapter_name = "fruiterie_440"
    banner = "Fruiterie 440"
    live_status = "live_verified"

    async def fetch_branch_specials(
        self,
        branch: BranchConfig,
        client: PoliteHttpClient,
        *,
        observed_at: datetime | None = None,
    ) -> tuple[list[RawOffer], SourceRunRecord]:
        now = observed_at or datetime.now(timezone.utc)
        res = await client.get(FRUITERIE_440_URL)
        if res.error:
            return [], SourceRunRecord(
                source_name=f"fruiterie_440:{branch.branch_id}",
                adapter=self.adapter_name,
                live_status=self.live_status,
                status="blocked" if res.blocked else "failed",
                error_message=res.error,
                fetched_at=now,
            )

        offers, listed = parse_fruiterie440_html(
            res.text,
            branch,
            source_url=res.final_url,
            observed_at=now,
            source_mode="live",
        )
        if not listed or not offers:
            status = "unverified_branch" if not offers and listed else "zero_result"
            err = (
                f"Configured branch {branch.branch_id!r} not in Fruiterie 440 listed branches {listed}"
                if not offers and listed
                else ""
            )
            return [], SourceRunRecord(
                source_name=f"fruiterie_440:{branch.branch_id}",
                adapter=self.adapter_name,
                live_status="unverified_branch" if status == "unverified_branch" else self.live_status,
                status=status,  # type: ignore[arg-type]
                error_message=err,
                fetched_at=now,
            )

        return offers, SourceRunRecord(
            source_name=f"fruiterie_440:{branch.branch_id}",
            adapter=self.adapter_name,
            live_status=self.live_status,
            status="success",
            items_raw=len(offers),
            items_kept=len(offers),
            fetched_at=now,
        )

    def load_fixture(
        self,
        fixture_path: str | Path,
        branch: BranchConfig,
        *,
        observed_at: datetime | None = None,
    ) -> tuple[list[RawOffer], SourceRunRecord]:
        now = observed_at or datetime.now(timezone.utc)
        html = Path(fixture_path).read_text(encoding="utf-8")
        offers, listed = parse_fruiterie440_html(
            html,
            branch,
            source_url=f"fixture://{Path(fixture_path).name}",
            observed_at=now,
            source_mode="fixture",
        )
        return offers, SourceRunRecord(
            source_name=f"fruiterie_440:{branch.branch_id}",
            adapter=self.adapter_name,
            live_status="fixture_only",
            status="success" if offers else ("unverified_branch" if listed else "zero_result"),
            items_raw=len(offers),
            items_kept=len(offers),
            fetched_at=now,
        )


def load_csv_baselines(
    csv_path: str | Path,
    branches: list[BranchConfig],
    *,
    shopping_date: date,
    max_age_days: int = 30,
    observed_at: datetime | None = None,
) -> tuple[list[tuple[RawOffer, bool]], SourceRunRecord]:
    """Load manually entered independent-store baselines from CSV with freshness enforcement.

    Returns list of `(RawOffer, is_stale)` plus SourceRunRecord.
    Missing prices (`price_cad == ""`) are skipped as usable offers but recorded cleanly; stale rows
    beyond `max_age_days` remain labelled `is_stale=True` (historical estimate).
    """
    now = observed_at or datetime.now(timezone.utc)
    p = Path(csv_path)
    if not p.exists():
        return [], SourceRunRecord(
            source_name="csv_baseline",
            adapter="csv_baseline",
            live_status="manual_baseline",
            status="zero_result",
            error_message=f"Baselines file not found: {p}",
            fetched_at=now,
        )

    branch_map = {b.branch_id: b for b in branches}
    results: list[tuple[RawOffer, bool]] = []
    missing_count = 0

    with open(p, "r", encoding="utf-8") as f:
        for idx, row in enumerate(csv.DictReader(f)):
            bid = (row.get("branch_id") or row.get("branch") or "").strip()
            bname = (row.get("branch_name") or "").strip()
            banner = (row.get("banner") or "").strip()
            product = (row.get("product") or "").strip()
            pkg_unit = (row.get("package_or_unit") or row.get("unit") or "").strip()
            price_str = (row.get("price_cad") or row.get("price") or "").strip()
            obs_date_str = (row.get("observed_date") or row.get("date") or "").strip()
            provenance = (row.get("provenance") or "manual_csv").strip()
            notes = (row.get("notes") or "").strip()

            branch_cfg = branch_map.get(bid)
            if branch_cfg:
                bname = bname or branch_cfg.name
                banner = banner or branch_cfg.banner

            if not price_str:
                missing_count += 1
                continue

            obs_date = date.fromisoformat(obs_date_str)
            age_days = (shopping_date - obs_date).days
            is_stale = age_days > max_age_days or age_days < -7

            cents = round_decimal_to_cents(Decimal(price_str.replace(",", ".")))
            post_t = None
            raw_name = product
            if pkg_unit.startswith("$"):
                # e.g. `$/lb`, `$/kg`, `$/un`
                post_t = pkg_unit.lstrip("$")
            else:
                raw_name = f"{product} {pkg_unit}".strip()

            obs_dt = datetime.combine(obs_date, time(12, 0), tzinfo=timezone.utc)
            off = RawOffer(
                source_name=f"csv_baseline:{bid}",
                adapter="csv_baseline",
                source_mode="manual_baseline",
                source_item_id=f"csv-{bid}-{idx}-{strip_accents(product)[:24].replace(' ', '_')}",
                merchant_name=banner or bid,
                branch_id=bid or None,
                branch_name=bname or None,
                location_scope=f"branch:{bid}" if bid else "unknown",
                branch_eligibility_verified=bool(bid),
                raw_name=raw_name,
                current_price_cents=cents,
                regular_price_cents=cents,
                post_price_text=post_t,
                sale_story="Historique (estimé)" if is_stale else "Baseline manuel",
                raw_description_weight=f"{pkg_unit} ({provenance}) {notes}".strip(),
                offer_conditions=provenance,
                valid_from=obs_dt,
                valid_to=None,
                observed_at=obs_dt,
                source_url=f"csv://{p.name}#row={idx + 2}",
                is_baseline_estimate=True,
                raw_payload={"observed_date": obs_date_str, "provenance": provenance, "is_stale": is_stale},
            )
            results.append((off, is_stale))

    rec = SourceRunRecord(
        source_name="csv_baseline",
        adapter="csv_baseline",
        live_status="manual_baseline",
        status="success" if results else "zero_result",
        items_raw=len(results) + missing_count,
        items_kept=len(results),
        error_message=f"{missing_count} baseline row(s) had missing prices" if missing_count else "",
        fetched_at=now,
    )
    return results, rec
