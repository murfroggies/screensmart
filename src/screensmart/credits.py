"""The data-source credits the dashboard shows, worded as each source's terms ask.

Kept here, not in the app, so the tests can check the exact wording.
"""
from __future__ import annotations

TMDB_NOTICE = "This product uses the TMDB API but is not endorsed or certified by TMDB."
TMDB_URL = "https://www.themoviedb.org"
TRENDS_LINE = "Data source: Google Trends (https://www.google.com/trends)"
TRENDS_URL = "https://www.google.com/trends"
YOUTUBE_TERMS_URL = "https://www.youtube.com/t/terms"
CLOSING = "ScreenSmart is a non-commercial student project at Sunway University. Forecasts are advice only."

# (source, text, links) in the order shown. Each link is (label, url) and is made clickable where its label
# appears in the text, or added after it.
CREDITS = [
    ("TMDB", TMDB_NOTICE, [("TMDB", TMDB_URL)]),
    ("OMDb", "US ratings from the OMDb API (omdbapi.com), licensed under CC BY-NC 4.0 and used for non-commercial "
             "purposes.", [("omdbapi.com", "https://www.omdbapi.com"),
                           ("CC BY-NC 4.0", "https://creativecommons.org/licenses/by-nc/4.0/")]),
    ("Google Trends", TRENDS_LINE, [("https://www.google.com/trends", TRENDS_URL)]),
    ("YouTube", "Trailer statistics come from YouTube through the YouTube Data API.",
     [("YouTube Terms of Service", YOUTUBE_TERMS_URL)]),
    ("Wikipedia", "Page views from the Wikimedia Analytics API (CC0).",
     [("Wikimedia Analytics API", "https://doc.wikimedia.org/generated-data-platform/aqs/analytics-api/")]),
    ("Box Office Mojo", "Box office figures from Box Office Mojo (boxofficemojo.com), via the public daily export at "
                        "github.com/tjwaterman99/boxofficemojo-scraper.",
     [("boxofficemojo.com", "https://www.boxofficemojo.com"),
      ("github.com/tjwaterman99/boxofficemojo-scraper", "https://github.com/tjwaterman99/boxofficemojo-scraper")]),
]


def credits_text() -> str:
    """Every credit line as plain text, closing line last."""
    return "\n".join([text for _, text, _ in CREDITS] + [CLOSING])
