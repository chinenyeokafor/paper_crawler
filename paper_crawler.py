import argparse
import logging
import os
import time
from pathlib import Path
import requests
import pandas as pd

logging.basicConfig(
    level=logging.DEBUG,
    format="%(asctime)s %(levelname)-7s %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

# ───────── CONFIG ─────────
def _load_api_key():
    """Load API key from .api-key file, env var, or return None."""
    key_file = Path(__file__).parent / ".api-key"
    if key_file.exists():
        key = key_file.read_text().strip()
        if key:
            return key
    return os.getenv("SEMANTIC_SCHOLAR_API_KEY")

API_KEY = _load_api_key()
EXPECTED_COLS = ["paper_id","title","abstract","year","venue","doi","arxiv"]

def api_get_with_retry(session, url, params, max_retries=5, context=""):
    """Generic retry wrapper for API requests."""
    for attempt in range(1, max_retries + 1):
        r = session.get(url, params=params)
        if r.status_code == 200:
            return r
        if r.status_code == 400:
            log.debug("400: no data for %s", context)
            return None
        if r.status_code == 429:
            wait = int(r.headers.get("Retry-After", "1"))
            log.debug("429 rate limit, waiting %ds (%d/%d)", wait, attempt, max_retries)
            time.sleep(wait)
        elif r.status_code in (500, 502, 503, 504):
            wait = min(2 ** attempt, 60)
            log.debug("%d server error, waiting %ds (%d/%d)", r.status_code, wait, attempt, max_retries)
            time.sleep(wait)
        else:
            r.raise_for_status()
    log.debug("Gave up on %s after %d retries", context, max_retries)
    return None

def extract_paper(p):
    """Extract paper data into standard dict."""
    return {
        "paper_id": p.get("paperId"),
        "title": (p.get("title") or "").replace("\n", " ").strip(),
        "abstract": (p.get("abstract") or "").replace("\n", " ").strip(),
        "year": p.get("year", 0),
        "venue": p.get("venue", ""),
        "doi": (p.get("externalIds") or {}).get("DOI"),
        "arxiv": (p.get("externalIds") or {}).get("ArXiv"),
    }

def filter_by_keywords(df, keywords):
    """Filter dataframe by keywords in title/abstract/venue."""
    if not keywords or df.empty:
        return df
    df["_tmp"] = df.fillna("").astype(str).agg(" ".join, axis=1).str.lower()
    df = df[df["_tmp"].apply(lambda txt: any(kw in txt for kw in keywords))]
    return df.drop(columns=["_tmp"])

def search_by_venue_bulk(session, venue_name, year_from, limit):
    """Search all papers in a venue."""
    url = "https://api.semanticscholar.org/graph/v1/paper/search/bulk"
    params = {
        "query": "",
        "venue": venue_name,
        "year": f"{year_from}-",
        "fields": "paperId,title,abstract,year,venue,externalIds",
        "limit": limit
    }
    all_rows = []
    log.debug("Bulk-searching venue='%s', year>=%d", venue_name, year_from)

    while True:
        r = api_get_with_retry(session, url, params, context=f"venue '{venue_name}'")
        if not r:
            break
        
        data = r.json().get("data", [])
        all_rows.extend([extract_paper(p) for p in data])
        log.debug("got %d items, total: %d", len(data), len(all_rows))
        
        token = r.json().get("next") or r.json().get("token")
        if not token:
            break
        params["token"] = token
        time.sleep(1)

    return pd.DataFrame(all_rows, columns=EXPECTED_COLS)

def fetch_forward_citations(session, paper_id, year_from):
    """Fetch papers that cite this paper."""
    url = f"https://api.semanticscholar.org/graph/v1/paper/{paper_id}/citations"
    rows, curr_page = [], 0
    log.debug("Fetching citations for %s", paper_id)
    
    while True:
        params = {
            "fields": "citingPaper.paperId,citingPaper.title,citingPaper.abstract,citingPaper.year,citingPaper.venue,citingPaper.externalIds",
            "limit": 1000,
            "offset": curr_page
        }
        r = api_get_with_retry(session, url, params, context=f"citations {paper_id}")
        if not r:
            break

        body = r.json()
        data = body.get("data")
        if data is None:
            # Publisher elided citations
            info = body.get("citedPaperInfo") or body.get("citingPaperInfo") or {}
            log.warning("Citations elided by publisher for %s (%s)", paper_id, info.get("title", "?"))
            break
        if not data:
            break
            
        for item in data:
            p = item.get("citingPaper", {})
            rows.append(extract_paper(p))
        
        curr_page += 1000
        time.sleep(1)
    
    log.debug("%d citations found", len(rows))
    return pd.DataFrame(rows, columns=EXPECTED_COLS)

def fetch_backward_references(session, paper_id, year_from, venue_name):
    """Fetch papers that this paper cites (its bibliography)."""
    url = f"https://api.semanticscholar.org/graph/v1/paper/{paper_id}/references"
    rows, curr_page = [], 0
    log.debug("Fetching references for %s in venue %s", paper_id, venue_name)

    while True:
        params = {
            "fields": "citedPaper.paperId,citedPaper.title,citedPaper.abstract,citedPaper.year,citedPaper.venue,citedPaper.externalIds",
            "limit": 1000,
            "offset": curr_page
        }
        r = api_get_with_retry(session, url, params, context=f"references {paper_id}")
        if not r:
            break

        body = r.json()
        data = body.get("data")
        if data is None:
            # Publisher elided references
            info = body.get("citingPaperInfo") or body.get("citedPaperInfo") or {}
            log.warning("References elided by publisher for %s (%s)", paper_id, info.get("title", "?"))
            break
        if not data:
            break

        for item in data:
            p = item.get("citedPaper", {})
            rows.append(extract_paper(p))

        curr_page += 1000
        time.sleep(1)

    log.debug("%d references found", len(rows))
    return pd.DataFrame(rows, columns=EXPECTED_COLS)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--venues", nargs="+", help="List of venue names")
    parser.add_argument("--venues_file", help="File of venue names, one per line")
    parser.add_argument("--year_from", type=int, default=2025, help="Earliest year")
    parser.add_argument("--limit", type=int, default=1000, help="Bulk-search page size")
    parser.add_argument("--keywords_file", help="File of keywords, one per line")
    parser.add_argument("--out_csv", default="harvest_bulk.csv", help="Output CSV")
    args = parser.parse_args()

    # Load venues
    if args.venues_file:
        with open(args.venues_file) as f:
            venues = [l.strip() for l in f if l.strip()]
    elif args.venues:
        venues = args.venues
    else:
        parser.error("Must supply --venues or --venues_file")

    # Load keywords
    keywords = []
    if args.keywords_file:
        with open(args.keywords_file) as f:
            keywords = [l.strip().lower() for l in f if l.strip()]
    else:
        parser.error("Must supply --keywords_file")

    # Prepare session
    session = requests.Session()
    if API_KEY:
        session.headers.update({"x-api-key": API_KEY})
        log.debug("Using API key")
    else:
        log.debug("No API key - using unauthenticated requests (lower rate limits)")

    all_results = []

    for venue in venues:
        # Search venue
        df_venue = search_by_venue_bulk(session, venue, args.year_from, args.limit)
        if df_venue.empty:
            log.debug("No papers found for '%s'", venue)
            continue

        # Apply keyword filter
        df_venue = filter_by_keywords(df_venue, keywords)
        log.debug("%d papers after keyword filter", len(df_venue))
        
        if df_venue.empty:
            log.debug("No papers passed keyword filter for '%s'", venue)
            continue

        df_venue["source"] = f"venue:{venue}"
        all_results.append(df_venue)

        # Fetch forward citations and backward references for each paper
        for _, paper in df_venue.iterrows():
            pid = paper["paper_id"]

            # Forward: papers that cite this one
            df_fwd = fetch_forward_citations(session, pid, args.year_from)
            if not df_fwd.empty:
                df_fwd = filter_by_keywords(df_fwd, keywords)
                log.debug("%d forward citations after keyword filter", len(df_fwd))
                if not df_fwd.empty:
                    df_fwd["source"] = f"cited_by:{pid}"
                    all_results.append(df_fwd)

            # Backward: papers this one cites
            df_bwd = fetch_backward_references(session, pid, args.year_from, venue)
            if not df_bwd.empty:
                df_bwd = filter_by_keywords(df_bwd, keywords)
                log.debug("%d backward references after keyword filter", len(df_bwd))
                if not df_bwd.empty:
                    df_bwd["source"] = f"ref_of:{pid}"
                    all_results.append(df_bwd)

    if not all_results:
        log.debug("No papers found.")
        return

    # Combine and deduplicate
    df_all = pd.concat(all_results, ignore_index=True).drop_duplicates(subset=["paper_id"])
    df_all.to_csv(args.out_csv, index=False)
    log.debug("Wrote %d papers to %s", len(df_all), args.out_csv)

    # Debug export without abstracts
    noabs_path = args.out_csv.replace(".csv", "_noabs.csv")
    df_all.drop(columns=["abstract"]).to_csv(noabs_path, index=False)
    log.debug("Wrote %d papers (no abstracts) to %s", len(df_all), noabs_path)

if __name__ == "__main__":
    main()
