"""
scrape_jobs.py
Scrapes job postings from Greenhouse and Lever — both are public JSON APIs,
no login required. Extracts role, required skills, company stage signals,
and hiring intent. Run: python scripts/scrape_jobs.py
"""

import json
import time
import requests
from pathlib import Path
from bs4 import BeautifulSoup
from tqdm import tqdm
from rich.console import Console

OUTPUT_DIR = Path("data/raw/jobs")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
console = Console()

# Companies using Greenhouse (public board API)
GREENHOUSE_COMPANIES = [
    "airbnb", "stripe", "notion", "figma", "linear", "vercel",
    "planetscale", "retool", "airtable", "brex", "ramp", "scale-ai",
    "huggingface", "anthropic", "cohere", "mistral",
]

# Companies using Lever (public API)
LEVER_COMPANIES = [
    "shopify", "netlify", "hashicorp", "datadog", "confluent",
    "dbtlabs", "segment", "amplitude", "mixpanel",
]

INDUSTRY_MAP = {
    "airbnb": ("Travel Tech", "Series Unknown/Public", "Consumer"),
    "stripe": ("Fintech", "Public", "B2B/B2C"),
    "notion": ("Productivity SaaS", "Series C", "B2B/B2C"),
    "figma": ("Design Tools", "Acquired", "B2B"),
    "linear": ("Dev Tools", "Series B", "B2B"),
    "vercel": ("Cloud/Infra", "Series D", "B2B"),
    "shopify": ("E-Commerce", "Public", "B2B/B2C"),
    "datadog": ("Observability", "Public", "B2B"),
    "amplitude": ("Analytics", "Public", "B2B"),
    "huggingface": ("AI/ML", "Series D", "B2B/Open Source"),
    "anthropic": ("AI Safety", "Series C+", "B2B/API"),
}


def scrape_greenhouse(company_slug: str) -> list[dict]:
    """Greenhouse has a clean public JSON API — no scraping needed."""
    url = f"https://boards-api.greenhouse.io/v1/boards/{company_slug}/jobs"
    try:
        resp = requests.get(url, timeout=10)
        if resp.status_code != 200:
            return []
        jobs_raw = resp.json().get("jobs", [])
    except Exception:
        return []

    industry, stage, market = INDUSTRY_MAP.get(company_slug, ("Technology", "Unknown", "B2B"))
    results = []

    for job in jobs_raw[:20]:  # cap at 20 per company
        title = job.get("title", "")
        location = job.get("location", {}).get("name", "")
        job_id = job.get("id", "")

        # Fetch full JD for skill extraction
        skills = []
        content = ""
        try:
            detail_url = f"https://boards-api.greenhouse.io/v1/boards/{company_slug}/jobs/{job_id}"
            detail = requests.get(detail_url, timeout=8).json()
            content = BeautifulSoup(detail.get("content", ""), "lxml").get_text(" ")
            skills = extract_skills_from_jd(content)
        except Exception:
            pass

        results.append({
            "source": "greenhouse",
            "company": company_slug,
            "company_industry": industry,
            "company_stage": stage,
            "company_market": market,
            "role_title": title,
            "location": location,
            "skills_required": skills,
            "seniority": infer_seniority(title),
            "department": infer_department(title),
            "jd_snippet": content[:400] if content else "",
        })

    return results


def scrape_lever(company_slug: str) -> list[dict]:
    """Lever also has a public JSON API."""
    url = f"https://api.lever.co/v0/postings/{company_slug}?mode=json"
    try:
        resp = requests.get(url, timeout=10)
        if resp.status_code != 200:
            return []
        postings = resp.json()
    except Exception:
        return []

    industry, stage, market = INDUSTRY_MAP.get(company_slug, ("Technology", "Unknown", "B2B"))
    results = []

    for job in postings[:20]:
        title = job.get("text", "")
        location = job.get("categories", {}).get("location", "")
        lists = job.get("lists", [])
        content = " ".join(
            BeautifulSoup(l.get("content", ""), "lxml").get_text(" ")
            for l in lists
        )
        skills = extract_skills_from_jd(content)

        results.append({
            "source": "lever",
            "company": company_slug,
            "company_industry": industry,
            "company_stage": stage,
            "company_market": market,
            "role_title": title,
            "location": location,
            "skills_required": skills,
            "seniority": infer_seniority(title),
            "department": infer_department(title),
            "jd_snippet": content[:400],
        })

    return results


SKILL_KEYWORDS = [
    "Python", "Go", "Rust", "TypeScript", "JavaScript", "Java", "C++",
    "React", "Node.js", "Kubernetes", "Docker", "Terraform", "AWS", "GCP",
    "PostgreSQL", "Redis", "Kafka", "Spark", "dbt", "Airflow",
    "PyTorch", "TensorFlow", "scikit-learn", "SQL", "GraphQL",
    "machine learning", "deep learning", "LLMs", "RAG", "fine-tuning",
    "distributed systems", "microservices", "system design",
    "data pipelines", "A/B testing", "causal inference",
    "product analytics", "growth", "SEO", "paid acquisition",
    "Figma", "design systems", "brand identity",
]


def extract_skills_from_jd(text: str) -> list[str]:
    """Simple keyword match — fast and good enough for signal extraction."""
    found = []
    text_lower = text.lower()
    for skill in SKILL_KEYWORDS:
        if skill.lower() in text_lower:
            found.append(skill)
    return found[:12]


def infer_seniority(title: str) -> str:
    title_l = title.lower()
    if any(x in title_l for x in ["vp", "director", "head of", "principal", "staff"]):
        return "leadership"
    elif any(x in title_l for x in ["senior", "sr.", "lead", "iii"]):
        return "senior"
    elif any(x in title_l for x in ["junior", "jr.", "associate", "entry"]):
        return "junior"
    elif "manager" in title_l:
        return "manager"
    else:
        return "mid"


def infer_department(title: str) -> str:
    title_l = title.lower()
    if any(x in title_l for x in ["engineer", "developer", "swe", "backend", "frontend", "fullstack", "platform", "infra"]):
        return "Engineering"
    elif any(x in title_l for x in ["data", "analytics", "ml", "machine learning", "scientist"]):
        return "Data/ML"
    elif any(x in title_l for x in ["design", "ux", "ui", "creative", "brand"]):
        return "Design"
    elif any(x in title_l for x in ["product", "pm", "program"]):
        return "Product"
    elif any(x in title_l for x in ["sales", "account", "revenue", "growth", "marketing"]):
        return "Sales/Marketing"
    elif any(x in title_l for x in ["recruiter", "talent", "people", "hr"]):
        return "People/Recruiting"
    else:
        return "Other"


def run():
    console.print("[bold blue]Reachly Job Board Scraper[/bold blue]\n")
    all_jobs = []

    console.print("Scraping Greenhouse companies...")
    for slug in tqdm(GREENHOUSE_COMPANIES, desc="Greenhouse"):
        jobs = scrape_greenhouse(slug)
        all_jobs.extend(jobs)
        out = OUTPUT_DIR / f"greenhouse_{slug}.json"
        with open(out, "w") as f:
            json.dump(jobs, f, indent=2)
        time.sleep(0.5)

    console.print("\nScraping Lever companies...")
    for slug in tqdm(LEVER_COMPANIES, desc="Lever"):
        jobs = scrape_lever(slug)
        all_jobs.extend(jobs)
        out = OUTPUT_DIR / f"lever_{slug}.json"
        with open(out, "w") as f:
            json.dump(jobs, f, indent=2)
        time.sleep(0.5)

    combined = OUTPUT_DIR.parent / "job_postings.json"
    with open(combined, "w") as f:
        json.dump(all_jobs, f, indent=2)

    console.print(f"\n[green]Scraped {len(all_jobs)} job postings[/green]")
    console.print(f"Saved to {combined}")


if __name__ == "__main__":
    run()
