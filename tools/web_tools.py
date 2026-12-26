
import requests
from bs4 import BeautifulSoup
from urllib.parse import quote


def web_search(query: str, max_results: int = 5) -> list[dict]:
    """Search the public web and return titles, snippets, and URLs."""

    max_results = max(1, min(max_results, 5))

    url = "https://html.duckduckgo.com/html/?q=" + quote(query)

    headers = {
        "User-Agent": "Mozilla/5.0"
    }

    response = requests.get(
        url,
        headers=headers,
        timeout=10
    )

    response.raise_for_status()

    soup = BeautifulSoup(response.text, "html.parser")

    results = []

    for result in soup.select(".result"):
        title_element = result.select_one(".result__title")
        snippet_element = result.select_one(".result__snippet")
        link_element = result.select_one(".result__url")

        if not title_element or not snippet_element:
            continue

        title = title_element.get_text(" ", strip=True)
        snippet = snippet_element.get_text(" ", strip=True)

        link = title_element.find("a")

        if not link:
            continue

        results.append({
            "title": title,
            "snippet": snippet,
            "url": link.get("href", ""),
        })

        if len(results) >= max_results:
            break

    return results
