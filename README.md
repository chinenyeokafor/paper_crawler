
Crawls papers from [Semantic Scholar](https://www.semanticscholar.org/) by venue, filters by keywords, and expands the search through forward citations and backward references.

## Setup

```bash
pip install requests pandas
```

**API key (optional):** Get one from [here](https://www.semanticscholar.org/product/api#api-key-form) and save to `.api-key`. Without it the script runs with lower rate limits.

## Usage

```bash
python paper_crawler.py \
  --venues_file venues.txt \
  --year_from 2011 \
  --keywords_file keywords.txt \
  --out_csv crawled_papers.csv
```

Edit `venues.txt` and `keywords.txt` (one entry per line) to match your search criteria. Venue names must match Semantic Scholar's naming.
