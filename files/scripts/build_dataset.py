import json
import random
from pathlib import Path
from rich.console import Console

OUTPUT_FILE = Path("data/training_pairs.jsonl")
GITHUB_FILE = Path("data/raw/github_profiles.json")
JOBS_FILE = Path("data/raw/job_postings.json")
LINKEDIN_FILE = Path("data/raw/linkedin_profiles.json")

console = Console()

TONES = ["Friendly", "Formal", "Persuasive", "Concise", "Casual"]
GOALS = ["Hiring", "Sales", "Networking"]


def load_json(path: Path) -> list:
    if not path.exists():
        console.print(f"[yellow]Not found: {path} — skipping[/yellow]")
        return []
    with open(path) as f:
        return json.load(f)


def github_to_lead(profile: dict) -> dict:
    """Convert scraped GitHub profile to structured lead dict."""
    return {
        "name": profile.get("name") or profile.get("username", "Unknown"),
        "company": profile.get("company", ""),
        "role": infer_role_from_github(profile),
        "industry": infer_industry_from_github(profile),
        "domain": profile.get("domain", "Software Engineering"),
        "seniority": profile.get("seniority", "mid"),
        "top_language": profile.get("top_language", ""),
        "top_repos": [r["name"] for r in profile.get("top_repos", [])[:2]],
        "total_stars": profile.get("total_stars", 0),
        "bio": profile.get("bio", ""),
        "source": "github",
    }


def infer_role_from_github(profile: dict) -> str:
    domain = profile.get("domain", "Software Engineering")
    seniority = profile.get("seniority", "mid")
    role_map = {
        ("ML/AI", "senior"): "Senior ML Engineer",
        ("ML/AI", "principal/staff"): "Staff ML Engineer",
        ("ML/AI", "mid"): "ML Engineer",
        ("Data Engineering", "senior"): "Senior Data Engineer",
        ("Data Engineering", "mid"): "Data Engineer",
        ("Frontend/Fullstack", "senior"): "Senior Software Engineer",
        ("Frontend/Fullstack", "mid"): "Software Engineer",
        ("Infrastructure/DevOps", "senior"): "Senior Platform Engineer",
        ("Infrastructure/DevOps", "mid"): "DevOps Engineer",
    }
    return role_map.get((domain, seniority), f"Software Engineer")


def infer_industry_from_github(profile: dict) -> str:
    company = (profile.get("company") or "").lower()
    domain = profile.get("domain", "")
    if any(x in company for x in ["stripe", "brex", "ramp", "plaid"]):
        return "Fintech"
    if any(x in company for x in ["airbnb", "booking", "expedia"]):
        return "Travel Tech"
    if "ml" in domain.lower() or "ai" in domain.lower():
        return "AI/ML"
    if "data" in domain.lower():
        return "Data/Analytics"
    return "Technology"


def job_to_lead(job: dict) -> dict:
    """Convert job posting to a hypothetical recruiter lead."""
    return {
        "name": "Recruiter / Hiring Manager",
        "company": job.get("company", ""),
        "role": job.get("role_title", ""),
        "industry": job.get("company_industry", "Technology"),
        "seniority": job.get("seniority", "mid"),
        "department": job.get("department", "Engineering"),
        "skills": job.get("skills_required", []),
        "company_stage": job.get("company_stage", ""),
        "source": "job_posting",
    }


def linkedin_to_lead(profile: dict) -> dict:
    return {
        "name": profile.get("name", ""),
        "company": profile.get("company", ""),
        "role": profile.get("role", ""),
        "industry": profile.get("industry", "Technology"),
        "seniority": profile.get("seniority", "mid"),
        "department": profile.get("department", "Engineering"),
        "source": "linkedin",
    }


def build_prompt(lead: dict, goal: str, tone: str) -> str:
    return (
        f"Generate a {tone.lower()} outreach email for the following lead:\n"
        + json.dumps({k: v for k, v in lead.items() if k != "source"})
        + f"\n\nGoal: {goal}\nTone: {tone}"
    )


def build_target_email(lead: dict, goal: str, tone: str) -> str:
    """
    Programmatically build a high-quality target email from lead signals.
    This is what the model learns to replicate — ground truth.
    """
    name = lead.get("name", "there").split()[0]
    company = lead.get("company", "your company")
    role = lead.get("role", "your role")
    industry = lead.get("industry", "your industry")
    seniority = lead.get("seniority", "mid")
    repos = lead.get("top_repos", [])
    stars = lead.get("total_stars", 0)
    skills = lead.get("skills", [])
    stage = lead.get("company_stage", "")
    bio = lead.get("bio", "")

    # Build opener from available signals
    if repos and goal == "Hiring":
        opener = f"I came across your {repos[0]} project — the engineering depth there is exactly the kind of background we look for."
    elif stars > 1000:
        opener = f"Your open-source work has accumulated some serious traction — {stars:,} stars signals you're solving real problems."
    elif bio:
        opener = f"Your background — {bio[:80].rstrip()} — caught my attention."
    elif stage:
        opener = f"I've been following {company}'s trajectory — the {stage} stage is where the most interesting engineering challenges emerge."
    elif skills:
        opener = f"I noticed {company} is investing heavily in {skills[0]} — that's a strong signal about where the technical priorities are."
    else:
        opener = f"Your work as {role} at {company} in the {industry} space caught my attention."

    # Tone-specific salutation
    sal = {
        "Friendly": f"Hope your week is off to a good start, {name}!",
        "Formal": f"Dear {name},",
        "Persuasive": f"Hi {name} — I'll get straight to the point.",
        "Concise": f"Hi {name},",
        "Casual": f"Hey {name} —",
    }[tone]

    # Goal-specific value prop
    vp = {
        "Hiring": f"I'm building out a {industry} team and looking for someone who's already operated at the level your background suggests — ownership of hard problems, not just execution on a spec.",
        "Sales": f"We work with {industry} teams to solve exactly the kind of {role.split()[-1].lower()}-adjacent challenges that surface at your stage. The ROI is measurable and fast.",
        "Networking": f"I'm working on something in the {industry} space and think there's genuine overlap with your experience at {company}. A 20-minute conversation could be valuable for both of us.",
    }[goal]

    # Tone-specific CTA
    cta = {
        "Friendly": "Would a 20-minute call this week work for you? Happy to work around your schedule.",
        "Formal": "I would welcome the opportunity to discuss this further at your earliest convenience.",
        "Persuasive": "Worth 15 minutes? I'll bring specifics — no slides.",
        "Concise": "Open to a quick call?",
        "Casual": "Want to chat? No agenda, just a conversation.",
    }[tone]

    subject = {
        "Hiring": f"Opportunity for a {role} — worth a look",
        "Sales": f"A quick idea for {company}'s {industry} team",
        "Networking": f"{role} at {company} — reaching out",
    }[goal]

    email = f"{sal}\n\n{opener}\n\n{vp}\n\n{cta}"

    fu1 = {
        "Friendly": f"Hey {name} — just bumping this up in case it got buried. Genuinely think there's something worth a conversation here.",
        "Formal": f"I am following up on my previous message. I remain interested in connecting at your convenience.",
        "Persuasive": f"Wanted to follow up — we're moving quickly and I'd hate for timing to be the only barrier here.",
        "Concise": "Following up. Still interested. Quick call?",
        "Casual": f"Hey — just bubbling this back up. No pressure at all.",
    }[tone]

    fu2 = {
        "Friendly": f"Last note from me, {name} — I don't want to crowd your inbox. If timing ever shifts, I'd love to reconnect.",
        "Formal": "I will close the loop on my end. The offer remains open should circumstances change.",
        "Persuasive": "Closing the loop — if priorities shift, I'm one message away.",
        "Concise": "Last one. No pressure.",
        "Casual": "Okay, last ping — promise. You know where to find me.",
    }[tone]

    return (
        f"Subject: {subject}\n\n{email}"
        f"\n\n---FOLLOWUP_1---\n\nSubject: Re: {subject}\n\n{fu1}"
        f"\n\n---FOLLOWUP_2---\n\nSubject: One last note — {company}\n\n{fu2}"
    )


def run():
    console.print("[bold blue]Building combined training dataset[/bold blue]\n")

    github_profiles = load_json(GITHUB_FILE)
    job_postings = load_json(JOBS_FILE)
    linkedin_profiles = load_json(LINKEDIN_FILE)

    all_pairs = []

    # --- Pairs from GitHub profiles ---
    console.print(f"Processing {len(github_profiles)} GitHub profiles...")
    for profile in github_profiles:
        if not profile.get("company"):
            continue
        lead = github_to_lead(profile)
        for goal in GOALS:
            tone = random.choice(TONES)
            pair = {
                "input": build_prompt(lead, goal, tone),
                "output": build_target_email(lead, goal, tone),
                "metadata": {"source": "github", "goal": goal, "tone": tone},
            }
            all_pairs.append(pair)

    # --- Pairs from job postings ---
    console.print(f"Processing {len(job_postings)} job postings...")
    for job in job_postings:
        if not job.get("company") or not job.get("role_title"):
            continue
        lead = job_to_lead(job)
        tone = random.choice(TONES)
        pair = {
            "input": build_prompt(lead, "Hiring", tone),
            "output": build_target_email(lead, "Hiring", tone),
            "metadata": {"source": "job_posting", "goal": "Hiring", "tone": tone},
        }
        all_pairs.append(pair)

    # --- Pairs from LinkedIn ---
    console.print(f"Processing {len(linkedin_profiles)} LinkedIn profiles...")
    for profile in linkedin_profiles:
        if not profile.get("company") or not profile.get("role"):
            continue
        lead = linkedin_to_lead(profile)
        for goal in random.sample(GOALS, 2):
            tone = random.choice(TONES)
            pair = {
                "input": build_prompt(lead, goal, tone),
                "output": build_target_email(lead, goal, tone),
                "metadata": {"source": "linkedin", "goal": goal, "tone": tone},
            }
            all_pairs.append(pair)

    # Load synthetic pairs if they exist
    synthetic_file = OUTPUT_FILE
    synthetic_pairs = []
    if synthetic_file.exists():
        with open(synthetic_file) as f:
            for line in f:
                line = line.strip()
                if line:
                    synthetic_pairs.append(json.loads(line))
        console.print(f"Loaded {len(synthetic_pairs)} synthetic pairs")

    all_pairs.extend(synthetic_pairs)
    random.shuffle(all_pairs)

    with open(OUTPUT_FILE, "w") as f:
        for pair in all_pairs:
            f.write(json.dumps(pair) + "\n")

    console.print(f"\n[green]Total training pairs: {len(all_pairs)}[/green]")
    console.print(f"Saved to {OUTPUT_FILE}")

    # Source breakdown
    sources: dict = {}
    for p in all_pairs:
        s = p.get("metadata", {}).get("source", "synthetic")
        sources[s] = sources.get(s, 0) + 1
    console.print("\nSource breakdown:")
    for s, c in sorted(sources.items(), key=lambda x: -x[1]):
        console.print(f"  {s}: {c}")


if __name__ == "__main__":
    run()
