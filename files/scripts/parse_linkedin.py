import json
import pandas as pd
from pathlib import Path
from rich.console import Console

INPUT_FILE = Path("data/linkedin_export.csv")
OUTPUT_FILE = Path("data/raw/linkedin_profiles.json")
OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
console = Console()

INDUSTRY_KEYWORDS = {
    "Fintech": ["stripe", "paypal", "square", "plaid", "brex", "ramp", "revolut", "fin", "bank", "payment", "finance", "capital"],
    "E-Commerce": ["shopify", "amazon", "etsy", "retail", "commerce", "shop", "store"],
    "SaaS/B2B": ["salesforce", "hubspot", "notion", "linear", "airtable", "software", "saas", "platform"],
    "Healthcare": ["health", "medical", "pharma", "hospital", "clinic", "biotech"],
    "Travel Tech": ["airbnb", "booking", "expedia", "travel", "hospitality", "hotel"],
    "Advertising": ["ogilvy", "wpp", "agency", "creative", "media", "advertising", "marketing"],
    "Data/Analytics": ["databricks", "snowflake", "looker", "analytics", "data", "intelligence"],
    "AI/ML": ["openai", "anthropic", "hugging", "cohere", "ai", "machine learning", "deepmind"],
    "Dev Tools": ["github", "gitlab", "vercel", "netlify", "developer", "devtools"],
    "Gaming": ["unity", "epic", "roblox", "game", "gaming", "studio"],
}


def infer_industry(company: str, position: str) -> str:
    text = (company + " " + position).lower()
    for industry, keywords in INDUSTRY_KEYWORDS.items():
        if any(kw in text for kw in keywords):
            return industry
    return "Technology"


def infer_seniority(position: str) -> str:
    pos = position.lower()
    if any(x in pos for x in ["cto", "ceo", "cfo", "chief", "vp", "vice president", "director", "head of", "partner"]):
        return "executive"
    elif any(x in pos for x in ["principal", "staff", "distinguished"]):
        return "principal/staff"
    elif any(x in pos for x in ["senior", "sr ", "sr.", "lead", "iii", "level 5", "l5"]):
        return "senior"
    elif any(x in pos for x in ["junior", "jr", "associate", "entry", "intern", "i ", " i"]):
        return "junior"
    elif "manager" in pos:
        return "manager"
    else:
        return "mid"


def infer_department(position: str) -> str:
    pos = position.lower()
    if any(x in pos for x in ["engineer", "developer", "swe", "backend", "frontend", "fullstack", "platform", "devops", "infra", "architect"]):
        return "Engineering"
    elif any(x in pos for x in ["data", "analytics", "scientist", "ml ", "machine learning", "ai ", "research"]):
        return "Data/ML"
    elif any(x in pos for x in ["design", "ux", "ui", "creative", "brand", "visual"]):
        return "Design/Creative"
    elif any(x in pos for x in ["product", " pm", "program manager"]):
        return "Product"
    elif any(x in pos for x in ["sales", "account", "revenue", "growth", "marketing", "sdr", "ae "]):
        return "Sales/Marketing"
    elif any(x in pos for x in ["recruit", "talent", "people", "hr", "human resources"]):
        return "People/Recruiting"
    elif any(x in pos for x in ["founder", "co-founder", "ceo", "cto"]):
        return "Founder/Executive"
    else:
        return "Other"


def run():
    if not INPUT_FILE.exists():
        console.print(f"[yellow]LinkedIn export not found at {INPUT_FILE}[/yellow]")
        console.print("Creating a small mock dataset instead for testing...\n")
        mock_profiles = generate_mock_profiles()
        with open(OUTPUT_FILE, "w") as f:
            json.dump(mock_profiles, f, indent=2)
        console.print(f"[green]Saved {len(mock_profiles)} mock profiles to {OUTPUT_FILE}[/green]")
        return

    df = pd.read_csv(INPUT_FILE, skiprows=3)  # LinkedIn adds 3 header rows
    df.columns = df.columns.str.strip()

    required_cols = {"First Name", "Last Name", "Company", "Position"}
    if not required_cols.issubset(set(df.columns)):
        console.print(f"[red]Unexpected CSV format. Found columns: {list(df.columns)}[/red]")
        return

    profiles = []
    for _, row in df.iterrows():
        company = str(row.get("Company", "")).strip()
        position = str(row.get("Position", "")).strip()

        if not company or not position or company == "nan":
            continue

        profile = {
            "source": "linkedin",
            "name": f"{row.get('First Name', '')} {row.get('Last Name', '')}".strip(),
            "company": company,
            "role": position,
            "industry": infer_industry(company, position),
            "seniority": infer_seniority(position),
            "department": infer_department(position),
            "connected_on": str(row.get("Connected On", "")),
        }
        profiles.append(profile)

    with open(OUTPUT_FILE, "w") as f:
        json.dump(profiles, f, indent=2)

    console.print(f"[green]Parsed {len(profiles)} LinkedIn connections[/green]")
    console.print(f"Saved to {OUTPUT_FILE}")

    dept_counts: dict = {}
    for p in profiles:
        dept_counts[p["department"]] = dept_counts.get(p["department"], 0) + 1
    console.print("\nDepartment breakdown:")
    for dept, count in sorted(dept_counts.items(), key=lambda x: -x[1]):
        console.print(f"  {dept}: {count}")


def generate_mock_profiles() -> list[dict]:
    return [
        {"source": "linkedin", "name": "Alex Chen", "company": "Stripe", "role": "Senior Software Engineer",
         "industry": "Fintech", "seniority": "senior", "department": "Engineering"},
        {"source": "linkedin", "name": "Priya Sharma", "company": "Airbnb", "role": "Data Science Lead",
         "industry": "Travel Tech", "seniority": "senior", "department": "Data/ML"},
        {"source": "linkedin", "name": "Marcus Johnson", "company": "Shopify", "role": "Head of Growth",
         "industry": "E-Commerce", "seniority": "leadership", "department": "Sales/Marketing"},
        {"source": "linkedin", "name": "Jamie Lee", "company": "Ogilvy", "role": "Creative Director",
         "industry": "Advertising", "seniority": "leadership", "department": "Design/Creative"},
        {"source": "linkedin", "name": "Sarah Okonkwo", "company": "Databricks", "role": "ML Engineer",
         "industry": "Data/Analytics", "seniority": "mid", "department": "Data/ML"},
    ]


if __name__ == "__main__":
    run()
