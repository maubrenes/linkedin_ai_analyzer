from __future__ import annotations

import asyncio
import hashlib
import random
import re
import unicodedata
from typing import Awaitable, Callable
from urllib.parse import parse_qs, urlencode, urlparse

import httpx
from bs4 import BeautifulSoup

from core.models import JobPosting

ProgressCallback = Callable[[dict], Awaitable[None]] | None

GUEST_SEARCH_URL = "https://www.linkedin.com/jobs-guest/jobs/api/seeMoreJobPostings/search"
GUEST_JOB_URL = "https://www.linkedin.com/jobs-guest/jobs/api/jobPosting/{job_id}"

PUBLIC_QUERY_KEYS = (
    "keywords",
    "location",
    "geoId",
    "f_TPR",
    "f_WT",
    "f_C",
    "f_E",
    "f_JT",
    "f_SB2",
    "distance",
    "sortBy",
    "start",
)

DEFAULT_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9,es;q=0.8",
    "Referer": "https://www.linkedin.com/jobs/search/",
}


def extract_job_id_from_url(url: str) -> str | None:
    """Extracts numeric LinkedIn job ID from a job view URL or query string."""
    match = re.search(r"/jobs/view/(?:[^/?#]*-)?(\d{6,})", url)
    if match:
        return match.group(1)

    parsed = urlparse(url)
    qs = parse_qs(parsed.query)
    for key in ("currentJobId", "jobId"):
        vals = qs.get(key)
        if vals and vals[0].isdigit():
            return vals[0]

    match_urn = re.search(r"jobPosting:(\d{6,})", url)
    if match_urn:
        return match_urn.group(1)

    return None


def build_linkedin_search_url(
    keywords: str,
    location: str = "",
    time_filter: str = "",
    work_mode: str = "",
) -> str:
    """Builds a clean public LinkedIn job search URL from simple keyword inputs."""
    kw = (keywords or "").strip()
    if not kw:
        raise ValueError("Please enter job title or keywords to search on LinkedIn.")

    params: dict[str, str] = {"keywords": kw}
    if (location or "").strip():
        params["location"] = location.strip()
    if (time_filter or "").strip() in ("r86400", "r604800", "r2592000"):
        params["f_TPR"] = time_filter.strip()
    if (work_mode or "").strip() in ("1", "2", "3", "2,3"):
        params["f_WT"] = work_mode.strip()

    return f"https://www.linkedin.com/jobs/search/?{urlencode(params)}"


def parse_linkedin_search_url(url: str) -> tuple[dict[str, str], list[str]]:
    """
    Translates any LinkedIn jobs search URL (public or logged-in search-results)
    into public guest API query params plus any seed job IDs embedded in the URL.
    """
    parsed = urlparse(url.strip())
    qs = parse_qs(parsed.query)

    params: dict[str, str] = {}
    for key in PUBLIC_QUERY_KEYS:
        if key in qs and qs[key] and qs[key][0].strip():
            params[key] = qs[key][0].strip()

    seed_ids: list[str] = []
    if "currentJobId" in qs:
        for val in qs["currentJobId"]:
            if val.strip().isdigit():
                seed_ids.append(val.strip())

    if "originToLandingJobPostings" in qs:
        for raw in qs["originToLandingJobPostings"]:
            for piece in raw.split(","):
                piece = piece.strip()
                if piece.isdigit() and piece not in seed_ids:
                    seed_ids.append(piece)

    return params, seed_ids


def _clean_html_text(element) -> str:
    if element is None:
        return ""
    for br in element.find_all("br"):
        br.replace_with("\n")
    for li in element.find_all("li"):
        li.insert_before("\n• ")
    text = element.get_text(separator="\n")
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.splitlines()]
    cleaned = "\n".join(line for line in lines if line)
    return cleaned.strip()


def _parse_search_cards(html: str) -> list[dict]:
    soup = BeautifulSoup(html, "html.parser")
    cards: list[dict] = []

    for li in soup.select("li"):
        job_id = None
        base_card = li.select_one("[data-entity-urn]")
        if base_card and base_card.get("data-entity-urn"):
            urn = str(base_card.get("data-entity-urn"))
            m = re.search(r"(\d{6,})", urn)
            if m:
                job_id = m.group(1)

        link = li.select_one("a.base-card__full-link, a[href*='/jobs/view/']")
        href = str(link.get("href", "")) if link else ""
        if not job_id and href:
            job_id = extract_job_id_from_url(href)

        if not job_id:
            continue

        title_el = li.select_one("h3.base-search-card__title, h3")
        company_el = li.select_one("h4.base-search-card__subtitle, h4")
        location_el = li.select_one("span.job-search-card__location")

        cards.append(
            {
                "job_id": job_id,
                "title": title_el.get_text(" ", strip=True) if title_el else "",
                "company": company_el.get_text(" ", strip=True) if company_el else "",
                "location_raw": location_el.get_text(" ", strip=True) if location_el else "",
                "url": f"https://www.linkedin.com/jobs/view/{job_id}/",
            }
        )

    return cards


def _parse_job_detail(job_id: str, html: str, fallback: dict | None = None) -> JobPosting | None:
    soup = BeautifulSoup(html, "html.parser")
    fallback = fallback or {}

    title_el = soup.select_one(
        "h2.top-card-layout__title, h1.top-card-layout__title, h2.topcard__title, h1"
    )
    company_el = soup.select_one(
        "a.topcard__org-name-link, span.topcard__flavor:first-of-type"
    )
    location_el = soup.select_one("span.topcard__flavor--bullet")
    desc_el = soup.select_one(
        "div.show-more-less-html__markup, div.description__text, section.description"
    )

    title = (
        title_el.get_text(" ", strip=True)
        if title_el
        else fallback.get("title", "")
    ) or "Untitled Role"
    company = (
        company_el.get_text(" ", strip=True)
        if company_el
        else fallback.get("company", "")
    ) or "Unknown Company"
    location_raw = (
        location_el.get_text(" ", strip=True)
        if location_el
        else fallback.get("location_raw", "")
    )
    description = _clean_html_text(desc_el)

    if not description:
        return None

    return JobPosting(
        job_id=job_id,
        title=title,
        company=company,
        location_raw=location_raw,
        url=f"https://www.linkedin.com/jobs/view/{job_id}/",
        description=description,
        source=fallback.get("source", "linkedin_search"),
    )


async def _fetch_with_retry(
    client: httpx.AsyncClient,
    url: str,
    params: dict | None = None,
    retries: int = 5,
    base_backoff: float = 2.5,
    on_retry: Callable[[int, int, int | str, float], Awaitable[None]] | None = None,
) -> httpx.Response | None:
    for attempt in range(1, retries + 1):
        try:
            resp = await client.get(url, params=params)
            if resp.status_code == 200:
                return resp
            if resp.status_code in (429, 502, 503, 504, 999):
                if attempt < retries:
                    wait = min(15.0, attempt * base_backoff + random.uniform(0.6, 1.8))
                    if on_retry is not None:
                        await on_retry(attempt, retries, resp.status_code, wait)
                    await asyncio.sleep(wait)
                    continue
            return resp
        except (httpx.TimeoutException, httpx.TransportError):
            if attempt < retries:
                wait = min(12.0, attempt * 1.8 + random.uniform(0.3, 1.0))
                if on_retry is not None:
                    await on_retry(attempt, retries, "timeout", wait)
                await asyncio.sleep(wait)
                continue
            return None
    return None


def _normalize_loc(text: str) -> str:
    nfkd = unicodedata.normalize("NFKD", text or "")
    stripped = "".join(ch for ch in nfkd if not unicodedata.combining(ch))
    return re.sub(r"\s+", " ", stripped).strip().lower()


def matches_location_filter(location_text: str, location_filter: str) -> bool:
    """Checks if a job's location matches any comma-separated term in location_filter."""
    terms = [_normalize_loc(t) for t in (location_filter or "").split(",") if t.strip()]
    if not terms:
        return True
    norm_loc = _normalize_loc(location_text)
    if not norm_loc:
        return True
    return any(term in norm_loc for term in terms)


def expand_search_queries(
    params: dict[str, str],
    location_filter: str = "",
) -> list[dict[str, str]]:
    """
    Fixes LinkedIn public guest API quirks:
    1. LinkedIn's guest API silently ignores comma-separated `geoId` values
       (e.g. `101739942,102108194`) and falls back to United States! Splitting
       them into individual single-`geoId` queries preserves exact location filtering.
    2. Company-cluster URLs include dummy `keywords=jobs` alongside `f_C=...`,
       which makes the guest API return 0 results unless removed.
    3. If the user explicitly provides `location_filter` (e.g. 'Costa Rica'),
       enforce it via `location=...` (removing conflicting `geoId`).
    """
    cleaned = dict(params)

    # Fix 2: remove dummy keywords=jobs when company filter f_C is present
    if cleaned.get("f_C") and cleaned.get("keywords", "").strip().lower() == "jobs":
        cleaned.pop("keywords", None)

    # Fix 3: explicit user location filter takes precedence so LinkedIn won't default to US
    loc_override = (location_filter or "").strip()
    if loc_override:
        cleaned.pop("geoId", None)
        cleaned["location"] = loc_override.split(",")[0].strip()
        return [cleaned]

    # Fix 1: split comma-separated geoIds into individual single-geoId queries
    raw_geo = cleaned.get("geoId", "").strip()
    if raw_geo and "," in raw_geo:
        geo_ids = [g.strip() for g in raw_geo.split(",") if g.strip().isdigit()]
        if geo_ids:
            queries: list[dict[str, str]] = []
            for gid in geo_ids:
                q = dict(cleaned)
                q["geoId"] = gid
                queries.append(q)
            return queries

    return [cleaned]


async def fetch_linkedin_jobs(
    urls_input: str,
    max_jobs: int = 25,
    on_progress: ProgressCallback = None,
    location_filter: str = "",
    skip_job_ids: set[str] | None = None,
    cached_hits_out: list[str] | None = None,
) -> tuple[list[JobPosting], list[str]]:
    """
    Collects public LinkedIn job postings from one or more LinkedIn search URLs
    or individual job URLs (one per line). `max_jobs` applies per search URL
    (up to 200 per link). Any job_id in `skip_job_ids` skips description download
    and is recorded in `cached_hits_out`. Returns (jobs, warnings).
    """
    raw_lines = [line.strip() for line in urls_input.splitlines() if line.strip()]
    urls = [line for line in raw_lines if line.startswith("http://") or line.startswith("https://")]

    if not urls:
        raise ValueError(
            "Please provide at least one valid LinkedIn URL starting with https://."
        )

    warnings: list[str] = []
    discovered: dict[str, dict] = {}
    loc_filter = (location_filter or "").strip()
    max_per_url = max(1, min(200, max_jobs))
    # Cap total jobs across multiple URLs to keep memory & runtime reasonable
    max_total = min(max_per_url * len(urls), 500)

    async def emit(payload: dict) -> None:
        if on_progress is not None:
            await on_progress(payload)

    async with httpx.AsyncClient(
        headers=DEFAULT_HEADERS,
        timeout=httpx.Timeout(25.0),
        follow_redirects=True,
    ) as client:
        for url_idx, url in enumerate(urls, start=1):
            if len(discovered) >= max_total:
                break

            # Case 1: Individual LinkedIn job URL (/jobs/view/123456)
            if "/jobs/view/" in url:
                jid = extract_job_id_from_url(url)
                if jid and jid not in discovered:
                    discovered[jid] = {
                        "job_id": jid,
                        "url": f"https://www.linkedin.com/jobs/view/{jid}/",
                        "source": "linkedin_url",
                    }
                continue

            # Case 2: LinkedIn search or search-results URL
            params, seed_ids = parse_linkedin_search_url(url)
            if not params and not seed_ids:
                warnings.append(
                    f"URL #{url_idx} does not contain recognizable LinkedIn job search parameters."
                )
                continue

            if not loc_filter and not params.get("geoId") and not params.get("location"):
                warnings.append(
                    f"URL #{url_idx} has no location or geoId parameter; LinkedIn may default to US results. "
                    "Add a Country / Location Filter (e.g. 'Costa Rica') to restrict results."
                )

            query_variants = expand_search_queries(params, location_filter=loc_filter) if params else []
            url_discovered_count = 0

            await emit(
                {
                    "type": "status",
                    "stage": "scraping",
                    "message": (
                        f"Fetching up to {max_per_url} LinkedIn listings from URL {url_idx}/{len(urls)}"
                        + (f" ({len(query_variants)} location queries)..." if len(query_variants) > 1 else "...")
                    ),
                }
            )

            # Fetch paginated public search results for each query variant
            # Uses gentler anti-429 pacing + automatic dual-sort pass (Relevance + Most Recent)
            max_start_offset = min(max(max_per_url * 3, 200), 975)

            async def paginate_query(base_params: dict[str, str], pass_label: str) -> None:
                nonlocal url_discovered_count
                q = dict(base_params)
                raw_start = str(q.pop("start", "0")).strip()
                start = int(raw_start) if raw_start.isdigit() else 0
                stale_pages = 0

                while (
                    url_discovered_count < max_per_url
                    and len(discovered) < max_total
                    and start <= max_start_offset
                ):
                    page_params = dict(q)
                    page_params["start"] = str(start)

                    async def _notify_retry(attempt: int, total_r: int, code: int | str, wait_s: float) -> None:
                        await emit(
                            {
                                "type": "status",
                                "stage": "scraping",
                                "message": (
                                    f"LinkedIn rate-limited pagination ({code}) at offset {start} — "
                                    f"retrying in {wait_s:.0f}s ({attempt}/{total_r - 1})..."
                                ),
                            }
                        )

                    resp = await _fetch_with_retry(
                        client,
                        GUEST_SEARCH_URL,
                        params=page_params,
                        retries=5,
                        base_backoff=2.8,
                        on_retry=_notify_retry,
                    )
                    if resp is None or resp.status_code != 200:
                        status_code = resp.status_code if resp is not None else "network error"
                        msg = (
                            f"LinkedIn stopped pagination ({status_code}) on {pass_label} at offset {start} "
                            f"after {url_discovered_count} jobs."
                        )
                        warnings.append(msg)
                        await emit({"type": "status", "stage": "scraping", "message": msg})
                        break

                    cards = _parse_search_cards(resp.text)
                    if not cards:
                        break

                    new_in_page = 0
                    for card in cards:
                        if loc_filter and card.get("location_raw") and not matches_location_filter(
                            card["location_raw"], loc_filter
                        ):
                            continue
                        jid = card["job_id"]
                        if jid not in discovered:
                            card["source"] = "linkedin_search"
                            discovered[jid] = card
                            new_in_page += 1
                            url_discovered_count += 1
                            if url_discovered_count >= max_per_url or len(discovered) >= max_total:
                                break

                    if new_in_page > 0 and url_discovered_count % 20 < new_in_page:
                        await emit(
                            {
                                "type": "status",
                                "stage": "scraping",
                                "message": f"Discovered {url_discovered_count}/{max_per_url} unique listings ({pass_label})...",
                            }
                        )

                    if new_in_page == 0:
                        stale_pages += 1
                        if stale_pages >= 2:
                            break
                    else:
                        stale_pages = 0

                    start += max(len(cards), 10)
                    await asyncio.sleep(random.uniform(1.1, 1.8))

            for q_params in query_variants:
                if url_discovered_count >= max_per_url or len(discovered) >= max_total:
                    break
                await paginate_query(q_params, "pass 1")

                # Dual-pass discovery: if LinkedIn capped pass 1 before reaching max_per_url,
                # scan the complementary sort order (Most Recent vs. Relevance) to uncover more unique jobs.
                if (
                    max_per_url > 25
                    and url_discovered_count < max_per_url
                    and len(discovered) < max_total
                ):
                    alt_params = dict(q_params)
                    alt_params.pop("start", None)
                    current_sort = alt_params.get("sortBy", "").strip().upper()
                    if current_sort == "DD":
                        alt_params["sortBy"] = "R"
                        alt_label = "Relevance pass"
                    else:
                        alt_params["sortBy"] = "DD"
                        alt_label = "Most Recent pass"

                    await emit(
                        {
                            "type": "status",
                            "stage": "scraping",
                            "message": (
                                f"Found {url_discovered_count}/{max_per_url} so far — scanning "
                                f"{alt_label} to find more unique listings..."
                            ),
                        }
                    )
                    await paginate_query(alt_params, alt_label)

            # Add any seed job IDs embedded in personalized search-results URLs
            for sid in seed_ids:
                if url_discovered_count >= max_per_url or len(discovered) >= max_total:
                    break
                if sid not in discovered:
                    discovered[sid] = {
                        "job_id": sid,
                        "url": f"https://www.linkedin.com/jobs/view/{sid}/",
                        "source": "linkedin_search",
                    }
                    url_discovered_count += 1

        if not discovered:
            raise ValueError(
                "No public LinkedIn job listings could be collected from the provided URL(s). "
                "LinkedIn may have rate-limited this IP or the link requires a logged-in session. "
                "Try a public search URL (linkedin.com/jobs/search/?keywords=...&location=...) "
                "or switch to the 'Paste Job Descriptions' tab."
            )

        all_discovered_items = list(discovered.items())[:max_total]
        skip_set = skip_job_ids or set()
        job_items: list[tuple[str, dict]] = []
        cached_ids_found: list[str] = []

        for jid, meta in all_discovered_items:
            if jid in skip_set:
                cached_ids_found.append(jid)
            else:
                job_items.append((jid, meta))

        if cached_hits_out is not None and cached_ids_found:
            cached_hits_out.extend(cached_ids_found)

        if cached_ids_found:
            await emit(
                {
                    "type": "status",
                    "stage": "cache",
                    "message": (
                        f"Found {len(all_discovered_items)} listings — reusing {len(cached_ids_found)} "
                        f"previously analyzed job(s) from cache, fetching {len(job_items)} new..."
                    ),
                }
            )

        if not job_items:
            await emit(
                {
                    "type": "status",
                    "stage": "scraping_done",
                    "message": f"All {len(cached_ids_found)} job(s) were already analyzed for this CV — loaded instantly from cache!",
                }
            )
            return [], warnings

        total_to_fetch = len(job_items)
        await emit(
            {
                "type": "status",
                "stage": "scraping_details",
                "message": f"Downloading full descriptions for {total_to_fetch} new job(s)...",
                "total": total_to_fetch,
            }
        )

        sem = asyncio.Semaphore(3)
        results_by_index: dict[int, JobPosting] = {}
        fetched_count = 0

        async def fetch_one(idx: int, jid: str, meta: dict) -> None:
            nonlocal fetched_count
            async with sem:
                await asyncio.sleep(random.uniform(0.35, 0.75))
                resp = await _fetch_with_retry(
                    client,
                    GUEST_JOB_URL.format(job_id=jid),
                    retries=4,
                    base_backoff=2.5,
                )
                fetched_count += 1
                if resp is not None and resp.status_code == 200:
                    posting = _parse_job_detail(jid, resp.text, fallback=meta)
                    if posting:
                        results_by_index[idx] = posting
                        await emit(
                            {
                                "type": "scraped",
                                "completed": fetched_count,
                                "total": total_to_fetch,
                                "title": posting.title,
                                "company": posting.company,
                            }
                        )
                        return

                warnings.append(f"Could not download full description for job ID {jid}.")
                await emit(
                    {
                        "type": "scraped",
                        "completed": fetched_count,
                        "total": total_to_fetch,
                        "title": meta.get("title", f"Job {jid}"),
                        "company": meta.get("company", ""),
                    }
                )

        await asyncio.gather(
            *(fetch_one(i, jid, meta) for i, (jid, meta) in enumerate(job_items))
        )

    # Deduplicate by (title, company) and enforce optional location_filter on final location
    jobs: list[JobPosting] = []
    seen_title_company: set[tuple[str, str]] = set()
    filtered_out_loc = 0
    dups_removed = 0
    downloaded_ok = len(results_by_index)

    for i in sorted(results_by_index.keys()):
        job = results_by_index[i]
        if loc_filter and job.location_raw and not matches_location_filter(job.location_raw, loc_filter):
            filtered_out_loc += 1
            continue
        key = (job.title.strip().lower(), job.company.strip().lower())
        if key in seen_title_company:
            dups_removed += 1
            continue
        seen_title_company.add(key)
        jobs.append(job)

    funnel_notes: list[str] = []
    failed_desc = total_to_fetch - downloaded_ok
    if failed_desc > 0:
        funnel_notes.append(f"{failed_desc} failed/rate-limited description download(s)")
    if dups_removed > 0:
        funnel_notes.append(f"{dups_removed} repost duplicate(s) removed")
    if filtered_out_loc > 0:
        funnel_notes.append(f"{filtered_out_loc} outside '{loc_filter}'")
        warnings.append(
            f"Filtered out {filtered_out_loc} job(s) outside '{loc_filter}'."
        )

    summary_line = (
        f"Collection summary: {total_to_fetch} found -> {downloaded_ok} descriptions downloaded "
        f"-> {len(jobs)} unique roles ready to evaluate"
        + (f" ({', '.join(funnel_notes)})." if funnel_notes else ".")
    )
    await emit({"type": "status", "stage": "scraping_done", "message": summary_line})

    if not jobs:
        raise ValueError(
            "No matching jobs remained after downloading descriptions"
            + (f" for location '{loc_filter}'." if loc_filter else ".")
            + " Check your LinkedIn URL or location filter, or paste job descriptions in the Manual tab."
        )

    return jobs, warnings


def parse_manual_jobs(raw_text: str) -> list[JobPosting]:
    """
    Parses one or more manually pasted job descriptions separated by '---' on its own line.
    Optional header lines supported:
      Title: Senior Data Analyst
      Company: Acme Corp
      Location: Remote
      URL: https://...
    """
    blocks = [b.strip() for b in re.split(r"\n\s*---+\s*\n", raw_text.strip()) if b.strip()]
    jobs: list[JobPosting] = []

    for idx, block in enumerate(blocks, start=1):
        lines = block.splitlines()
        title = ""
        company = ""
        location_raw = ""
        url = ""
        body_lines: list[str] = []

        header_done = False
        for line in lines:
            stripped = line.strip()
            if not header_done and ":" in stripped:
                key, val = stripped.split(":", 1)
                k = key.strip().lower()
                v = val.strip()
                if k in ("title", "titulo", "título", "role", "puesto") and not title:
                    title = v
                    continue
                if k in ("company", "empresa") and not company:
                    company = v
                    continue
                if k in ("location", "ubicacion", "ubicación") and not location_raw:
                    location_raw = v
                    continue
                if k in ("url", "link", "enlace") and not url:
                    url = v
                    continue
            header_done = True
            body_lines.append(line)

        description = "\n".join(body_lines).strip() or block

        # Fallback title/company detection from first line like "Program Manager | Acme"
        if not title and lines:
            first = lines[0].strip()
            if len(first) <= 100 and ("|" in first or " - " in first):
                sep = "|" if "|" in first else " - "
                parts = [p.strip() for p in first.split(sep, 1)]
                title = parts[0]
                if not company and len(parts) > 1:
                    company = parts[1]
            elif len(first) <= 80:
                title = first

        title = title or f"Manual Position #{idx}"
        company = company or "Not specified"
        digest = hashlib.md5(f"{title}|{company}|{description[:200]}".encode("utf-8")).hexdigest()[:10]
        job_id = extract_job_id_from_url(url) if url else f"manual-{digest}"

        jobs.append(
            JobPosting(
                job_id=job_id or f"manual-{digest}",
                title=title,
                company=company,
                location_raw=location_raw,
                url=url,
                description=description,
                source="manual",
            )
        )

    if not jobs:
        raise ValueError("Please paste at least one job description.")
    return jobs
