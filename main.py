import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Dict, List, Optional

import requests


GROQ_API_URL = "https://api.groq.com/openai/v1/chat/completions"
GROQ_MODEL = "llama-3.1-8b-instant"
TIMEOUT = 10


def configure_stdout() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def clean_text(value: Any) -> str:
    if not value:
        return ""
    text = re.sub(r"<[^>]+>", " ", str(value))
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def request_json(url: str, *, params: Optional[Dict[str, Any]] = None, headers: Optional[Dict[str, str]] = None) -> Any:
    response = requests.get(url, params=params, headers=headers, timeout=TIMEOUT)
    response.raise_for_status()
    return response.json()


def github_slug(company: str) -> str:
    return re.sub(r"[^a-z0-9-]", "", company.lower().replace(" ", "-"))


def fetch_wikipedia(company: str) -> Dict[str, Any]:
    try:
        search_data = request_json(
            "https://en.wikipedia.org/w/api.php",
            params={
                "action": "query",
                "list": "search",
                "srsearch": company,
                "format": "json",
                "srlimit": 3,
            },
            headers={"User-Agent": "agent-company-profiler/1.0"},
        )
        rows = search_data.get("query", {}).get("search", [])
        title = rows[0].get("title", company) if rows else company
        summary = clean_text(rows[0].get("snippet", "")) if rows else ""
        url = f"https://en.wikipedia.org/wiki/{title.replace(' ', '_')}"

        try:
            summary_data = request_json(
                f"https://en.wikipedia.org/api/rest_v1/page/summary/{requests.utils.quote(title)}",
                headers={"User-Agent": "agent-company-profiler/1.0"},
            )
            summary = clean_text(summary_data.get("extract")) or summary
            url = summary_data.get("content_urls", {}).get("desktop", {}).get("page", url)
        except Exception:
            pass

        return {
            "name": "Wikipedia",
            "data": {"title": title, "summary": summary, "url": url},
            "error": None,
        }
    except Exception as exc:
        return {"name": "Wikipedia", "data": {}, "error": f"{type(exc).__name__}: {exc}"}


def fetch_github(company: str) -> Dict[str, Any]:
    slug = github_slug(company)
    headers = {"Accept": "application/vnd.github+json", "User-Agent": "agent-company-profiler/1.0"}
    try:
        org = request_json(f"https://api.github.com/orgs/{slug}", headers=headers)
        repos = request_json(
            f"https://api.github.com/orgs/{slug}/repos",
            params={"sort": "updated", "direction": "desc", "per_page": 10},
            headers=headers,
        )
        repo_rows = []
        languages = {}
        for repo in repos[:10]:
            language = repo.get("language") or "Unspecified"
            languages[language] = languages.get(language, 0) + 1
            repo_rows.append(
                {
                    "name": repo.get("name", ""),
                    "description": clean_text(repo.get("description")),
                    "language": language,
                    "stars": repo.get("stargazers_count", 0),
                    "forks": repo.get("forks_count", 0),
                    "updated": repo.get("updated_at", "")[:10],
                    "url": repo.get("html_url", ""),
                }
            )
        return {
            "name": "GitHub",
            "data": {
                "login": org.get("login", slug),
                "name": org.get("name") or org.get("login", slug),
                "description": clean_text(org.get("description")),
                "public_repos": org.get("public_repos"),
                "followers": org.get("followers"),
                "blog": org.get("blog"),
                "location": org.get("location"),
                "url": org.get("html_url"),
                "repos": repo_rows,
                "languages": languages,
            },
            "error": None,
        }
    except Exception as exc:
        return {"name": "GitHub", "data": {}, "error": f"{type(exc).__name__}: {exc}"}


def fetch_hackernews(company: str) -> Dict[str, Any]:
    try:
        data = request_json(
            "https://hn.algolia.com/api/v1/search_by_date",
            params={"query": company, "tags": "story", "hitsPerPage": 10},
        )
        mentions = []
        for hit in data.get("hits", [])[:10]:
            title = clean_text(hit.get("title") or hit.get("story_title") or "Untitled Hacker News story")
            url = hit.get("url") or f"https://news.ycombinator.com/item?id={hit.get('objectID')}"
            mentions.append(
                {
                    "title": title,
                    "url": url,
                    "points": hit.get("points", 0) or 0,
                    "comments": hit.get("num_comments", 0) or 0,
                    "date": hit.get("created_at", "")[:10],
                }
            )
        return {"name": "Hacker News", "data": {"mentions": mentions}, "error": None}
    except Exception as exc:
        return {"name": "Hacker News", "data": {}, "error": f"{type(exc).__name__}: {exc}"}


def fetch_all(company: str) -> Dict[str, Dict[str, Any]]:
    fetchers = [fetch_wikipedia, fetch_github, fetch_hackernews]
    results = {}
    with ThreadPoolExecutor(max_workers=3) as executor:
        futures = [executor.submit(fetcher, company) for fetcher in fetchers]
        for future in as_completed(futures):
            result = future.result()
            results[result["name"]] = result
    return results


def groq_profile(company: str, results: Dict[str, Dict[str, Any]], failures: List[str]) -> Optional[str]:
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        return None

    wiki = results.get("Wikipedia", {}).get("data", {})
    github = results.get("GitHub", {}).get("data", {})
    hn = results.get("Hacker News", {}).get("data", {})
    prompt = f"""
Company: {company}

Wikipedia overview:
{wiki}

GitHub organization and repos:
{github}

Recent Hacker News mentions:
{hn}

Failures:
{failures or "None"}

Write a factual company profile. Focus on who they are, what they build, how big they appear,
their public technical footprint, and recent technology/news signals. Use only the supplied data.

Required headings exactly:
Company Overview
Products
Tech Stack
Team Size signals
Recent News
"""
    try:
        response = requests.post(
            GROQ_API_URL,
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            json={
                "model": GROQ_MODEL,
                "messages": [
                    {"role": "system", "content": "You are a factual company profiler. Avoid speculation."},
                    {"role": "user", "content": prompt},
                ],
                "temperature": 0.15,
                "max_tokens": 1300,
            },
            timeout=TIMEOUT,
        )
        response.raise_for_status()
        return response.json()["choices"][0]["message"]["content"].strip()
    except Exception as exc:
        failures.append(f"Groq API failed: {type(exc).__name__}: {exc}")
        return None


def fallback_profile(company: str, results: Dict[str, Dict[str, Any]], failures: List[str]) -> str:
    wiki = results.get("Wikipedia", {}).get("data", {})
    github = results.get("GitHub", {}).get("data", {})
    hn = results.get("Hacker News", {}).get("data", {})
    repos = github.get("repos", [])
    mentions = hn.get("mentions", [])
    languages = github.get("languages", {})
    language_text = ", ".join(f"{name} ({count})" for name, count in sorted(languages.items())) or "No repository language data available."

    lines = [
        "Company Overview",
        wiki.get("summary") or github.get("description") or f"No overview was retrieved for {company}.",
    ]
    if wiki.get("url"):
        lines.append(f"Source: {wiki['url']}")

    lines.extend(["", "Products"])
    if repos:
        for repo in repos[:5]:
            description = repo["description"] or "No description provided."
            lines.append(f"- {repo['name']}: {description} ({repo['stars']} stars, updated {repo['updated']})")
    else:
        lines.append("- No GitHub repositories were retrieved to infer products or developer-facing projects.")

    lines.extend(["", "Tech Stack"])
    lines.append(f"- Public GitHub language signals: {language_text}")
    if repos:
        top_repo = max(repos, key=lambda repo: repo.get("stars", 0))
        lines.append(f"- Most visible retrieved repo: {top_repo['name']} using {top_repo['language']} with {top_repo['stars']} stars.")

    lines.extend(["", "Team Size signals"])
    if github:
        lines.append(f"- GitHub public repos: {github.get('public_repos', 'unknown')}")
        lines.append(f"- GitHub followers: {github.get('followers', 'unknown')}")
        if github.get("location"):
            lines.append(f"- Listed location: {github['location']}")
    else:
        lines.append("- No GitHub organization profile was retrieved, so team-size signals are limited.")
    lines.append("- Exact employee count is not available from the queried APIs unless stated in source text.")

    lines.extend(["", "Recent News"])
    if mentions:
        for mention in mentions[:7]:
            lines.append(
                f"- {mention['date']} - {mention['title']} ({mention['points']} points, {mention['comments']} comments): {mention['url']}"
            )
    else:
        lines.append("- No recent Hacker News mentions were retrieved.")

    if failures:
        lines.append("")
        lines.extend(f"- {failure}" for failure in failures)

    return "\n".join(lines)


def main() -> None:
    configure_stdout()
    company = os.environ.get("TASK", "").strip()
    if not company:
        print(
            "Company Overview\n"
            "No TASK environment variable was provided.\n\n"
            "Products\n"
            "- Set TASK to a company name and run the agent again.\n\n"
            "Tech Stack\n"
            "- No technical footprint was queried.\n\n"
            "Team Size signals\n"
            "- No team-size signals were queried.\n\n"
            "Recent News\n"
            "- No recent mentions were queried."
        )
        return

    results = fetch_all(company)
    failures = [f"{name} failed: {result['error']}" for name, result in results.items() if result.get("error")]
    report = groq_profile(company, results, failures) or fallback_profile(company, results, failures)
    print(report)


if __name__ == "__main__":
    main()
