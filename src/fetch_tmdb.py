import os
import time
import pandas as pd
import requests
from dotenv import load_dotenv

load_dotenv()
TOKEN = os.getenv("TMDB_READ_ACCESS_TOKEN")
if not TOKEN:
    raise ValueError("TMDB_READ_ACCESS_TOKEN not found in .env")

HEADERS = {
    "accept": "application/json",
    "Authorization": f"Bearer {TOKEN}",
}

INPUT_CSV = "data/processed/movies_clean.csv"
OUTPUT_CSV = "data/processed/movies_tmdb.csv"
SAVE_EVERY = 100  # Save progress every 100 movies


def fetch_movie(session: requests.Session, tmdb_id: int) -> dict:
    url = f"https://api.themoviedb.org/3/movie/{tmdb_id}"
    try:
        resp = session.get(url, headers=HEADERS, timeout=10)
        if resp.status_code == 200:
            data = resp.json()
            return {
                "tmdbId": tmdb_id,
                "overview": data.get("overview", ""),
                "tagline": data.get("tagline", ""),
                "original_language": data.get("original_language", ""),
                "status": "ok",
            }
        elif resp.status_code == 404:
            return {"tmdbId": tmdb_id, "overview": "", "tagline": "", "original_language": "", "status": "not_found"}
        elif resp.status_code == 429:
            # Rate limited: wait a moment and retry once
            time.sleep(2)
            resp = session.get(url, headers=HEADERS, timeout=10)
            if resp.status_code == 200:
                data = resp.json()
                return {
                    "tmdbId": tmdb_id,
                    "overview": data.get("overview", ""),
                    "tagline": data.get("tagline", ""),
                    "original_language": data.get("original_language", ""),
                    "status": "ok",
                }
        return {"tmdbId": tmdb_id, "overview": "", "tagline": "", "original_language": "", "status": f"error_{resp.status_code}"}
    except requests.RequestException:
        return {"tmdbId": tmdb_id, "overview": "", "tagline": "", "original_language": "", "status": "network_error"}


def main():
    movies = pd.read_csv(INPUT_CSV)
    all_ids = movies["tmdbId"].unique().tolist()

    # Load already-fetched rows if resuming
    if os.path.exists(OUTPUT_CSV):
        done_df = pd.read_csv(OUTPUT_CSV)
        done_ids = set(done_df["tmdbId"].tolist())
        results = done_df.to_dict("records")
        print(f"Resuming: {len(done_ids)} already fetched.")
    else:
        done_ids = set()
        results = []

    remaining = [mid for mid in all_ids if mid not in done_ids]
    print(f"Remaining to fetch: {len(remaining)} movies")

    session = requests.Session()
    new_count = 0

    try:
        for i, mid in enumerate(remaining, start=1):
            row = fetch_movie(session, mid)
            results.append(row)
            new_count += 1

            # Small pause so we stay polite to TMDB's API
            time.sleep(0.05)

            if new_count % SAVE_EVERY == 0:
                pd.DataFrame(results).to_csv(OUTPUT_CSV, index=False)
                print(f"Progress: {len(results)}/{len(all_ids)} saved.")
    except KeyboardInterrupt:
        print("\nStopped by user! Saving progress before exit...")
    finally:
        pd.DataFrame(results).to_csv(OUTPUT_CSV, index=False)
        print(f"Done! Total saved in {OUTPUT_CSV}: {len(results)}")


if __name__ == "__main__":
    main()