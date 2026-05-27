import os
import json
import time
import requests
from pathlib import Path
from tqdm import tqdm
from rich.console import Console

GITHUB_TOKEN = os.getenv("GITHUB_TOKEN")
OUTPUT_DIR = Path("data/raw/github")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

HEADERS = {
    "Authorization": f"token {GITHUB_TOKEN}",
    "Accept": "application/vnd.github.v3+json",
}

console = Console()

SEED_USERS = [
    "gaearon", "torvalds", "antirez", "kelseyhightower", "mitchellh",
    "sindresorhus", "tj", "nicowillis", "mrdoob", "yyx990803",
    "andrewng", "karpathy", "fchollet", "peterroelants", "jakevdp",
    "tmrowco", "explosion-ai", "huggingface",
    "dhh", "jasonfried", "paulg",
    "rauchg", "mrmrs", "jxnblk",
]


def get_user_profile(username: str) -> dict | None:
    url = f"https://api.github.com/users/{username}"
    resp = requests.get(url, headers=HEADERS, timeout=10)
    if resp.status_code == 404:
        return None
    if resp.status_code == 403:
        console.print("[yellow]Rate limited — sleeping 60s[/yellow]")
        time.sleep(60)
        return get_user_profile(username)
    resp.raise_for_status()
    return resp.json()


def get_user_repos(username: str, limit: int = 10) -> list[dict]:
    url = f"https://api.github.com/users/{username}/repos"
    params = {"sort": "stars", "per_page": limit, "type": "owner"}
    resp = requests.get(url, headers=HEADERS, params=params, timeout=10)
    if resp.status_code != 200:
        return []
    repos = resp.json()
    return [
        {
            "name": r["name"],
            "description": r.get("description", ""),
            "language": r.get("language", ""),
            "stars": r.get("stargazers_count", 0),
            "topics": r.get("topics", []),
            "updated_at": r.get("updated_at", ""),
        }
        for r in repos
        if not r["fork"]
    ]


def get_recent_activity(username: str) -> dict:
    url = f"https://api.github.com/users/{username}/events/public"
    resp = requests.get(url, headers=HEADERS, params={"per_page": 30}, timeout=10)
    if resp.status_code != 200:
        return {}

    events = resp.json()
    push_count = sum(1 for e in events if e["type"] == "PushEvent")
    pr_count = sum(1 for e in events if e["type"] == "PullRequestEvent")
    issue_count = sum(1 for e in events if e["type"] == "IssuesEvent")
    repos_touched = list({e["repo"]["name"].split("/")[1] for e in events})[:5]

    return {
        "recent_pushes": push_count,
        "recent_prs": pr_count,
        "recent_issues": issue_count,
        "repos_recently_active": repos_touched,
    }


def extract_lead_signals(profile: dict, repos: list, activity: dict) -> dict:

    followers = profile.get("followers", 0)
    total_stars = sum(r["stars"] for r in repos)
    if followers > 5000 or total_stars > 10000:
        seniority = "principal/staff"
    elif followers > 500 or total_stars > 1000:
        seniority = "senior"
    elif followers > 100:
        seniority = "mid"
    else:
        seniority = "junior/unknown"

 
    lang_count: dict[str, int] = {}
    for r in repos:
        if r["language"]:
            lang_count[r["language"]] = lang_count.get(r["language"], 0) + 1
    top_lang = max(lang_count, key=lang_count.get) if lang_count else "Unknown"


    all_topics = [t for r in repos for t in r["topics"]]
    ml_signals = {"machine-learning", "deep-learning", "pytorch", "tensorflow", "nlp"}
    web_signals = {"react", "nextjs", "vue", "frontend", "css", "javascript"}
    data_signals = {"data-science", "pandas", "spark", "sql", "analytics"}
    infra_signals = {"kubernetes", "terraform", "devops", "docker", "golang", "rust"}

    topic_set = set(all_topics) | {top_lang.lower()}
    if topic_set & ml_signals:
        domain = "ML/AI"
    elif topic_set & data_signals:
        domain = "Data Engineering"
    elif topic_set & infra_signals:
        domain = "Infrastructure/DevOps"
    elif topic_set & web_signals:
        domain = "Frontend/Fullstack"
    else:
        domain = "Software Engineering"

    return {
        "source": "github",
        "username": profile.get("login", ""),
        "name": profile.get("name") or profile.get("login", ""),
        "bio": profile.get("bio", "") or "",
        "company": (profile.get("company") or "").lstrip("@"),
        "location": profile.get("location", "") or "",
        "blog": profile.get("blog", "") or "",
        "followers": followers,
        "public_repos": profile.get("public_repos", 0),
        "top_language": top_lang,
        "domain": domain,
        "seniority": seniority,
        "top_repos": repos[:3],
        "total_stars": total_stars,
        "activity": activity,
        "topics": list(set(all_topics))[:10],
    }


def scrape_user(username: str) -> dict | None:
    profile = get_user_profile(username)
    if not profile:
        return None
    repos = get_user_repos(username)
    activity = get_recent_activity(username)
    return extract_lead_signals(profile, repos, activity)


def run():
    console.print("[bold blue]Reachly GitHub Scraper[/bold blue]")
    console.print(f"Scraping {len(SEED_USERS)} seed users + their networks...\n")

    all_usernames = list(SEED_USERS)

  
    for seed in SEED_USERS[:5]:
        try:
            resp = requests.get(
                f"https://api.github.com/users/{seed}/followers",
                headers=HEADERS,
                params={"per_page": 20},
                timeout=10,
            )
            if resp.status_code == 200:
                followers = [u["login"] for u in resp.json()]
                all_usernames.extend(followers)
        except Exception:
            pass
        time.sleep(0.5)

    all_usernames = list(dict.fromkeys(all_usernames))  
    console.print(f"Total targets: {len(all_usernames)}\n")

    results = []
    for username in tqdm(all_usernames, desc="Scraping"):
        out_file = OUTPUT_DIR / f"{username}.json"
        if out_file.exists():
            with open(out_file) as f:
                results.append(json.load(f))
            continue

        lead = scrape_user(username)
        if lead:
            with open(out_file, "w") as f:
                json.dump(lead, f, indent=2)
            results.append(lead)
        time.sleep(0.8)  

    console.print(f"\n[green]Scraped {len(results)} GitHub profiles[/green]")
    console.print(f"Saved to {OUTPUT_DIR}")

    combined = OUTPUT_DIR.parent / "github_profiles.json"
    with open(combined, "w") as f:
        json.dump(results, f, indent=2)
    console.print(f"Combined file: {combined}")


if __name__ == "__main__":
    run()
