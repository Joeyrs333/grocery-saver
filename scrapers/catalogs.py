"""Storefront catalog adapters for Super C, Metro, Maxi, and Provigo (PC Express).

Live verification note (2026-12-07):
- Super C (`/epicerie-en-ligne/recherche`): blocked with HTTP 403 Cloudflare challenge.
- Metro (`/epicerie-en-ligne/recherche`): blocked with HTTP 403 WAF page.
- Maxi (`www.maxi.ca`): blocked with HTTP 403 Akamai EdgeSuite Access Denied.
- Provigo (`www.provigo.ca`): blocked with HTTP 403 Akamai EdgeSuite Access Denied.

Accordingly, all four catalog adapters default to `live_status = "fixture_only"`, while providing
full JSON-LD, `__NEXT_DATA__`, HTML, and PC Express JSON parsers with strict branch-location
verification and regular/promotional/loyalty price separation.
"""

from __future__ import annotations

import json
import re
from abc import ABC, abstractmethod
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from bs4 import BeautifulSoup

from core.models import BranchConfig, RawOffer, SourceRunRecord, round_decimal_to_cents
from scrapers.flipp import parse_iso_timestamp
from scrapers.http import PoliteHttpClient


def verify_branch_context(
    configured: BranchConfig,
    observed_store_id: str | None,
    observed_store_name: str | None = None,
) -> tuple[bool, str]:
    """Ensure catalog payload belongs to the exact configured branch.

    Never assigns one branch's price to another or accepts missing store context.
    """
    if not configured.store_id:
        return False, f"Missing verified store_id in config for branch {configured.branch_id!r}"
    if not observed_store_id:
        return False, f"Catalog payload missing storeId for branch {configured.branch_id!r}"
    if str(observed_store_id).strip().lower() != str(configured.store_id).strip().lower():
        return (
            False,
            f"Branch mismatch for {configured.branch_id!r}: expected store_id={configured.store_id!r}, got {observed_store_id!r}",
        )
    if observed_store_name and configured.name:
        # Soft check only if names are completely contradictory? No, store_id match is authoritative;
        # still log if completely unrelated? Keep store_id authoritative.
        pass
    return True, ""


def _parse_money_str_to_cents(val: Any) -> int | None:
    if val is None or val == "":
        return None
    if isinstance(val, (int, float)):
        return round_decimal_to_cents(val)
    text = str(val).strip()
    m = re.search(r"(\d+(?:[.,]\d{1,2})?)", text)
    if not m:
        return None
    num = m.group(1).replace(",", ".")
    cents = round_decimal_to_cents(num)
    if "¢" in text and "." not in num and "," not in text:
        cents = int(num)
    return cents


class CatalogAdapter(ABC):
    adapter_name: str = "base"
    banner: str = ""
    live_status: str = "fixture_only"

    @abstractmethod
    def parse_payload(
        self,
        raw_content: str,
        branch: BranchConfig,
        *,
        source_url: str = "",
        observed_at: datetime | None = None,
        source_mode: str = "fixture",
    ) -> tuple[list[RawOffer], str]:
        """Parse HTML or JSON catalog payload for *branch*, returning `(offers, branch_error)`."""

    async def fetch_branch_catalog(
        self,
        branch: BranchConfig,
        queries: list[str],
        client: PoliteHttpClient | None = None,
        *,
        allow_live_probe: bool = False,
        observed_at: datetime | None = None,
    ) -> tuple[list[RawOffer], SourceRunRecord]:
        now = observed_at or datetime.now(timezone.utc)
        if not branch.store_id:
            return [], SourceRunRecord(
                source_name=f"{self.adapter_name}:{branch.branch_id}",
                adapter=self.adapter_name,
                live_status="unverified_branch",
                status="unverified_branch",
                items_raw=0,
                items_kept=0,
                error_message=f"Branch {branch.branch_id!r} has no verified store_id; catalog pull skipped",
                fetched_at=now,
            )
        if not allow_live_probe or self.live_status == "fixture_only" or client is None:
            return [], SourceRunRecord(
                source_name=f"{self.adapter_name}:{branch.branch_id}",
                adapter=self.adapter_name,
                live_status="fixture_only",
                status="blocked",
                items_raw=0,
                items_kept=0,
                error_message=f"{self.banner} catalog endpoint is fixture_only (live endpoint blocked by WAF/anti-bot on 2026-12-07 probe)",
                fetched_at=now,
            )
        return await self._fetch_live(branch, queries, client, now)

    async def _fetch_live(
        self,
        branch: BranchConfig,
        queries: list[str],
        client: PoliteHttpClient,
        now: datetime,
    ) -> tuple[list[RawOffer], SourceRunRecord]:
        return [], SourceRunRecord(
            source_name=f"{self.adapter_name}:{branch.branch_id}",
            adapter=self.adapter_name,
            live_status="fixture_only",
            status="blocked",
            error_message="Live catalog disabled",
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
        p = Path(fixture_path)
        content = p.read_text(encoding="utf-8")
        offers, err = self.parse_payload(
            content,
            branch,
            source_url=f"fixture://{p.name}",
            observed_at=now,
            source_mode="fixture",
        )
        if err:
            return [], SourceRunRecord(
                source_name=f"{self.adapter_name}:{branch.branch_id}",
                adapter=self.adapter_name,
                live_status="unverified_branch",
                status="unverified_branch",
                items_raw=0,
                items_kept=0,
                error_message=err,
                fetched_at=now,
            )
        return offers, SourceRunRecord(
            source_name=f"{self.adapter_name}:{branch.branch_id}",
            adapter=self.adapter_name,
            live_status="fixture_only",
            status="success" if offers else "zero_result",
            items_raw=len(offers),
            items_kept=len(offers),
            fetched_at=now,
        )


class MetroFamilyCatalogAdapter(CatalogAdapter):
    """Shared parser supporting Metro & Super C HTML, JSON-LD, and `__NEXT_DATA__` payloads."""

    def parse_payload(
        self,
        raw_content: str,
        branch: BranchConfig,
        *,
        source_url: str = "",
        observed_at: datetime | None = None,
        source_mode: str = "fixture",
    ) -> tuple[list[RawOffer], str]:
        now = observed_at or datetime.now(timezone.utc)
        soup = BeautifulSoup(raw_content, "html.parser")

        observed_store_id = None
        observed_store_name = None

        # 1. Check meta/data attributes for branch verification
        store_el = soup.select_one("[data-store-id], [data-branch-id], .selected-store, #selected-store")
        if store_el:
            observed_store_id = store_el.get("data-store-id") or store_el.get("data-branch-id")
            observed_store_name = store_el.get_text(" ", strip=True)

        # 2. Try __NEXT_DATA__ first if present
        next_script = soup.find("script", id="__NEXT_DATA__")
        if next_script and next_script.string:
            try:
                next_data = json.loads(next_script.string)
                props = next_data.get("props", {}).get("pageProps", {})
                observed_store_id = observed_store_id or props.get("storeId") or props.get("store", {}).get("id")
                observed_store_name = observed_store_name or props.get("storeName") or props.get("store", {}).get("name")
                ok, err = verify_branch_context(branch, observed_store_id, observed_store_name)
                if not ok:
                    return [], err
                products = props.get("products") or props.get("searchResults") or []
                return self._parse_next_products(products, branch, source_url, now, source_mode), ""
            except json.JSONDecodeError:
                pass

        # 3. Try JSON-LD Product / ItemList
        ld_scripts = soup.find_all("script", type="application/ld+json")
        ld_products: list[dict[str, Any]] = []
        for sc in ld_scripts:
            if not sc.string:
                continue
            try:
                doc = json.loads(sc.string)
            except json.JSONDecodeError:
                continue
            items = doc if isinstance(doc, list) else [doc]
            for obj in items:
                if not isinstance(obj, dict):
                    continue
                if obj.get("@type") == "GroceryStore" or obj.get("branchCode"):
                    observed_store_id = observed_store_id or obj.get("branchCode") or obj.get("identifier")
                    observed_store_name = observed_store_name or obj.get("name")
                elif obj.get("@type") == "ItemList":
                    for el in obj.get("itemListElement", []):
                        prod = el.get("item", el) if isinstance(el, dict) else None
                        if isinstance(prod, dict) and prod.get("@type") == "Product":
                            ld_products.append(prod)
                elif obj.get("@type") == "Product":
                    ld_products.append(obj)

        ok, err = verify_branch_context(branch, observed_store_id, observed_store_name)
        if not ok:
            return [], err

        offers: list[RawOffer] = []
        if ld_products:
            offers.extend(self._parse_jsonld_products(ld_products, branch, source_url, now, source_mode))

        # 4. Also parse HTML product tiles when present (deduplicating against JSON-LD by source_item_id)
        html_offers = self._parse_html_cards(soup, branch, source_url, now, source_mode)
        seen = {o.source_item_id for o in offers}
        for ho in html_offers:
            if ho.source_item_id not in seen:
                offers.append(ho)
                seen.add(ho.source_item_id)

        return offers, ""

    def _parse_next_products(
        self,
        products: list[dict[str, Any]],
        branch: BranchConfig,
        source_url: str,
        now: datetime,
        source_mode: str,
    ) -> list[RawOffer]:
        offers: list[RawOffer] = []
        for idx, p in enumerate(products):
            sku = str(p.get("sku") or p.get("code") or p.get("id") or f"next-{idx}")
            name = str(p.get("name") or p.get("title") or "").strip()
            if not name:
                continue
            fmt = str(p.get("format") or p.get("size") or "").strip()
            reg_c = _parse_money_str_to_cents(p.get("regularPrice"))
            promo_c = _parse_money_str_to_cents(p.get("promoPrice"))
            loyalty_c = _parse_money_str_to_cents(p.get("memberPrice") or p.get("moiPrice"))
            cur_c = promo_c if promo_c is not None else reg_c if reg_c is not None else loyalty_c
            loyalty_prog = "moi" if loyalty_c is not None else None
            conds = str(p.get("conditions") or "")
            if loyalty_c is not None and promo_c is None and reg_c and loyalty_c < reg_c:
                conds = (conds + " Prix membre Moi").strip()
            offers.append(
                RawOffer(
                    source_name=f"{self.adapter_name}:{branch.branch_id}",
                    adapter=self.adapter_name,
                    source_mode=source_mode,  # type: ignore[arg-type]
                    source_item_id=sku,
                    merchant_name=self.banner,
                    branch_id=branch.branch_id,
                    branch_name=branch.name,
                    location_scope=f"branch:{branch.branch_id}",
                    branch_eligibility_verified=True,
                    raw_name=f"{name} {fmt}".strip(),
                    brand=p.get("brand"),
                    upc=p.get("upc"),
                    current_price_cents=cur_c,
                    regular_price_cents=reg_c,
                    promo_price_cents=promo_c,
                    loyalty_price_cents=loyalty_c,
                    loyalty_program=loyalty_prog,
                    post_price_text=p.get("unitPriceText"),
                    sale_story=p.get("promoBadge"),
                    raw_description_weight=fmt,
                    offer_conditions=conds,
                    valid_from=parse_iso_timestamp(p.get("validFrom")),
                    valid_to=parse_iso_timestamp(p.get("validTo")),
                    observed_at=now,
                    source_url=source_url,
                    raw_payload=p,
                )
            )
        return offers

    def _parse_jsonld_products(
        self,
        products: list[dict[str, Any]],
        branch: BranchConfig,
        source_url: str,
        now: datetime,
        source_mode: str,
    ) -> list[RawOffer]:
        offers: list[RawOffer] = []
        for idx, p in enumerate(products):
            sku = str(p.get("sku") or p.get("gtin13") or p.get("productID") or f"ld-{idx}")
            name = str(p.get("name") or "").strip()
            brand_obj = p.get("brand")
            brand = brand_obj.get("name") if isinstance(brand_obj, dict) else brand_obj
            offer_obj = p.get("offers") or {}
            if isinstance(offer_obj, list):
                offer_obj = offer_obj[0] if offer_obj else {}
            price_c = _parse_money_str_to_cents(offer_obj.get("price"))
            offers.append(
                RawOffer(
                    source_name=f"{self.adapter_name}:{branch.branch_id}",
                    adapter=self.adapter_name,
                    source_mode=source_mode,  # type: ignore[arg-type]
                    source_item_id=sku,
                    merchant_name=self.banner,
                    branch_id=branch.branch_id,
                    branch_name=branch.name,
                    location_scope=f"branch:{branch.branch_id}",
                    branch_eligibility_verified=True,
                    raw_name=name,
                    brand=str(brand) if brand else None,
                    upc=p.get("gtin13") or p.get("gtin12"),
                    current_price_cents=price_c,
                    regular_price_cents=price_c,
                    valid_to=parse_iso_timestamp(offer_obj.get("priceValidUntil")),
                    observed_at=now,
                    source_url=offer_obj.get("url") or source_url,
                    raw_payload=p,
                )
            )
        return offers

    def _parse_html_cards(
        self,
        soup: BeautifulSoup,
        branch: BranchConfig,
        source_url: str,
        now: datetime,
        source_mode: str,
    ) -> list[RawOffer]:
        offers: list[RawOffer] = []
        for idx, card in enumerate(soup.select(".default-product-tile, .product-tile, [data-product-code]")):
            code = card.get("data-product-code") or card.get("data-sku") or f"html-{idx}"
            title_el = card.select_one(".head__title, .product-title, h3, h2")
            if not title_el:
                continue
            title = title_el.get_text(" ", strip=True)
            brand_el = card.select_one(".head__brand, .product-brand")
            fmt_el = card.select_one(".head__unit-details, .product-format, .unit-details")
            fmt = fmt_el.get_text(" ", strip=True) if fmt_el else ""
            reg_el = card.select_one(".price-update-regular, .regular-price, [data-regular-price]")
            promo_el = card.select_one(".price-update-promo, .promo-price, [data-promo-price]")
            moi_el = card.select_one(".price-update-moi, .loyalty-price, [data-moi-price]")
            reg_c = _parse_money_str_to_cents(reg_el.get("data-regular-price") if reg_el and reg_el.has_attr("data-regular-price") else (reg_el.get_text() if reg_el else None))
            promo_c = _parse_money_str_to_cents(promo_el.get("data-promo-price") if promo_el and promo_el.has_attr("data-promo-price") else (promo_el.get_text() if promo_el else None))
            moi_c = _parse_money_str_to_cents(moi_el.get("data-moi-price") if moi_el and moi_el.has_attr("data-moi-price") else (moi_el.get_text() if moi_el else None))
            cur_c = promo_c if promo_c is not None else reg_c if reg_c is not None else moi_c
            rate_el = card.select_one(".price-rate, .post-price")
            rate_txt = rate_el.get_text(" ", strip=True) if rate_el else ""
            cond_el = card.select_one(".promo-conditions, .offer-conditions")
            cond_txt = cond_el.get_text(" ", strip=True) if cond_el else ""
            if moi_c is not None and promo_c is None and reg_c and moi_c < reg_c:
                cond_txt = (cond_txt + " Prix membre Moi").strip()
            offers.append(
                RawOffer(
                    source_name=f"{self.adapter_name}:{branch.branch_id}",
                    adapter=self.adapter_name,
                    source_mode=source_mode,  # type: ignore[arg-type]
                    source_item_id=str(code),
                    merchant_name=self.banner,
                    branch_id=branch.branch_id,
                    branch_name=branch.name,
                    location_scope=f"branch:{branch.branch_id}",
                    branch_eligibility_verified=True,
                    raw_name=f"{title} {fmt}".strip(),
                    brand=brand_el.get_text(" ", strip=True) if brand_el else None,
                    upc=card.get("data-upc"),
                    current_price_cents=cur_c,
                    regular_price_cents=reg_c,
                    promo_price_cents=promo_c,
                    loyalty_price_cents=moi_c,
                    loyalty_program="moi" if moi_c is not None else None,
                    post_price_text=rate_txt or None,
                    raw_description_weight=f"{fmt} {rate_txt}".strip(),
                    offer_conditions=cond_txt,
                    valid_from=parse_iso_timestamp(card.get("data-valid-from")),
                    valid_to=parse_iso_timestamp(card.get("data-valid-to")),
                    observed_at=now,
                    source_url=source_url,
                )
            )
        return offers


class SuperCCatalogAdapter(MetroFamilyCatalogAdapter):
    adapter_name = "superc"
    banner = "Super C"
    live_status = "fixture_only"


class MetroCatalogAdapter(MetroFamilyCatalogAdapter):
    adapter_name = "metro"
    banner = "Metro"
    live_status = "fixture_only"


class PCExpressCatalogAdapter(CatalogAdapter):
    """PC Express storefront JSON/HTML parser for Maxi & Provigo."""

    def parse_payload(
        self,
        raw_content: str,
        branch: BranchConfig,
        *,
        source_url: str = "",
        observed_at: datetime | None = None,
        source_mode: str = "fixture",
    ) -> tuple[list[RawOffer], str]:
        now = observed_at or datetime.now(timezone.utc)
        data: dict[str, Any] | None = None

        stripped = raw_content.lstrip()
        if stripped.startswith("{"):
            data = json.loads(raw_content)
        else:
            soup = BeautifulSoup(raw_content, "html.parser")
            next_sc = soup.find("script", id="__NEXT_DATA__")
            if next_sc and next_sc.string:
                nd = json.loads(next_sc.string)
                data = nd.get("props", {}).get("pageProps", {})

        if not isinstance(data, dict):
            return [], f"Unrecognized PC Express payload for {branch.branch_id!r}"

        observed_store_id = (
            data.get("storeId")
            or data.get("store", {}).get("storeId")
            or data.get("store", {}).get("id")
        )
        observed_store_name = data.get("storeName") or data.get("store", {}).get("name")
        ok, err = verify_branch_context(branch, observed_store_id, observed_store_name)
        if not ok:
            return [], err

        results = data.get("results") or data.get("products") or []
        offers: list[RawOffer] = []
        for idx, item in enumerate(results):
            if not isinstance(item, dict):
                continue
            code = str(item.get("code") or item.get("articleNumber") or item.get("id") or f"pcx-{idx}")
            name = str(item.get("name") or item.get("title") or "").strip()
            if not name:
                continue
            brand = item.get("brand")
            pkg_size = str(item.get("packageSize") or item.get("size") or "").strip()
            upc = item.get("upc") or item.get("gtin")

            prices = item.get("prices") if isinstance(item.get("prices"), dict) else {}
            reg_raw = prices.get("regular") if prices else item.get("regularPrice")
            promo_raw = prices.get("promo") if prices else item.get("promoPrice")
            loyalty_raw = prices.get("pcOptimum") if prices else item.get("memberPrice")

            reg_c = _parse_money_str_to_cents(reg_raw)
            promo_c = _parse_money_str_to_cents(promo_raw)
            loyalty_c = _parse_money_str_to_cents(loyalty_raw)

            # Regular or promo is standard checkout price; loyalty is tracked explicitly
            cur_c = promo_c if promo_c is not None else reg_c if reg_c is not None else loyalty_c
            conds = str(item.get("conditions") or "")
            if loyalty_c is not None and promo_c is None and reg_c and loyalty_c < reg_c:
                conds = (conds + " Prix membre PC Optimum").strip()

            rate_txt = str(item.get("priceUnit") or prices.get("unit") or "").strip()
            offers.append(
                RawOffer(
                    source_name=f"{self.adapter_name}:{branch.branch_id}",
                    adapter=self.adapter_name,
                    source_mode=source_mode,  # type: ignore[arg-type]
                    source_item_id=code,
                    merchant_name=self.banner,
                    branch_id=branch.branch_id,
                    branch_name=branch.name,
                    location_scope=f"branch:{branch.branch_id}",
                    branch_eligibility_verified=True,
                    raw_name=f"{name} {pkg_size}".strip(),
                    brand=str(brand) if brand else None,
                    upc=str(upc) if upc else None,
                    current_price_cents=cur_c,
                    regular_price_cents=reg_c,
                    promo_price_cents=promo_c,
                    loyalty_price_cents=loyalty_c,
                    loyalty_program="pc_optimum" if loyalty_c is not None else None,
                    post_price_text=rate_txt or None,
                    sale_story=item.get("badge"),
                    raw_description_weight=f"{pkg_size} {rate_txt}".strip(),
                    offer_conditions=conds,
                    valid_from=parse_iso_timestamp(item.get("validFrom")),
                    valid_to=parse_iso_timestamp(item.get("validTo")),
                    observed_at=now,
                    source_url=str(item.get("url") or source_url),
                    allergen_evidence_complete=bool(item.get("allergenEvidenceComplete", False)),
                    raw_payload=item,
                )
            )
        return offers, ""


class MaxiCatalogAdapter(PCExpressCatalogAdapter):
    adapter_name = "maxi"
    banner = "Maxi"
    live_status = "fixture_only"


class ProvigoCatalogAdapter(PCExpressCatalogAdapter):
    adapter_name = "provigo"
    banner = "Provigo"
    live_status = "fixture_only"


def get_catalog_adapter(name: str) -> CatalogAdapter | None:
    mapping: dict[str, CatalogAdapter] = {
        "superc": SuperCCatalogAdapter(),
        "metro": MetroCatalogAdapter(),
        "maxi": MaxiCatalogAdapter(),
        "provigo": ProvigoCatalogAdapter(),
    }
    return mapping.get(name)
