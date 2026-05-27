import json
import random
import argparse
from pathlib import Path
from itertools import product as iterproduct
from rich.console import Console

OUTPUT_FILE = Path("data/training_pairs.jsonl")
OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
console = Console()

# --- Domain-specific components ---

TECH_OPENERS = [
    "I came across your {repo} repo — the approach to {skill} stood out immediately.",
    "Your {tenure}-year stint at {company} building {domain} systems is exactly the kind of background we look for.",
    "Saw your talk on {skill} at {event} — the tradeoffs you walked through were the most honest take I've heard.",
    "I've been following your work on distributed {domain} — the {repo} architecture in particular.",
    "Your OSS contributions to {repo} showed up in our tech radar last quarter. Impressive depth.",
    "The way you've approached {skill} at {company} aligns closely with problems we're solving right now.",
]

DATA_OPENERS = [
    "Your paper on {skill} in two-sided marketplace experiments was one of the more rigorous treatments I've read.",
    "I've been following your work on {domain} — the methodology you described in your {event} talk was particularly compelling.",
    "Your {tenure} years building {domain} pipelines at {company} maps directly to what we're architecting.",
    "The causal inference framework you published caught our team's attention — especially the {skill} component.",
    "I noticed your {repo} repo tackles {skill} in a way most teams work around rather than solve.",
    "Your background combining {skill} with {domain} is genuinely rare — most people have one or the other.",
]

CREATIVE_OPENERS = [
    "The rebrand work you led at {company} — the balance between {skill} and usability at scale — has been on my mind.",
    "I've admired your approach to {domain} since the {event} campaign. That kind of restraint is hard to pull off.",
    "Your portfolio work for {company} showed a level of {skill} that signals someone who thinks in systems, not just executions.",
    "The visual identity system you built for {company} is genuinely one of the better examples of {skill} I've seen this year.",
    "I saw your {event} case study — the way you preserved {skill} while scaling the brand was textbook.",
    "Your {tenure}-year arc at {company} across {domain} is a rare mix in a market full of specialists.",
]

COMMERCE_OPENERS = [
    "I noticed {company} expanded into {market} last quarter — impressive timing given current headwinds.",
    "Your {tenure} years scaling growth at {company} in {industry} has directly relevant parallels to what we're building.",
    "The {event} you mentioned in your last post about {skill} — that's the exact problem we solve.",
    "I've been watching how {company} has approached {domain} and the results speak for themselves.",
    "Your background in {skill} and {domain} at companies like {company} is exactly the lens we need.",
    "The playbook you ran at {company} during the {event} push is what got you on my radar.",
]

VALUE_PROPS = {
    "Hiring": [
        "We're building the next layer of {domain} infrastructure and need someone who's already solved the hard problems.",
        "The team is small, the problem is real, and the scope is larger than the title suggests.",
        "We have a {domain} challenge that I think would genuinely interest someone at your level.",
        "I'm looking for someone to own a hard {domain} problem from architecture to production — not just execute on a spec.",
        "We're at the stage where one great {seniority}-level hire in {domain} changes the trajectory of the product.",
    ],
    "Sales": [
        "We work with {industry} teams like yours to cut {domain} overhead by ~60% without adding headcount.",
        "Teams at companies like {company} are using us to {domain} in half the time their current stack requires.",
        "The specific problem you're facing in {domain} — we've helped three companies your size solve it this quarter.",
        "I think there's a straightforward way to improve {domain} metrics at {company} without a major lift.",
        "Most {industry} teams we talk to are leaving significant {domain} efficiency on the table. Yours may be too.",
    ],
    "Networking": [
        "I'm building something in the {domain} space and would love your perspective as someone who's done it at scale.",
        "I think there's real overlap between what you're working on at {company} and where our work is heading.",
        "I'd love to trade notes on {domain} — I think the conversation would be worthwhile for both of us.",
        "Your take on {skill} specifically — I'd genuinely value 20 minutes to hear how you think about it.",
        "I've been working on a {domain} problem and your background is uniquely relevant to it.",
    ],
}

CTAS = {
    "Friendly": [
        "Would a 20-minute call this week work for you?",
        "Open to a quick call? I'll keep it focused.",
        "Would love to find 15 minutes — happy to work around your schedule.",
    ],
    "Formal": [
        "I would welcome the opportunity to connect at your earliest convenience.",
        "Please let me know if a brief call would be feasible in the coming weeks.",
        "I would appreciate the chance to discuss this further at a time that suits you.",
    ],
    "Persuasive": [
        "Worth 15 minutes? I'll bring specifics, not slides.",
        "I'd rather show than tell — can we find 20 minutes this week?",
        "One conversation could clarify whether this is worth pursuing. Are you open to it?",
    ],
    "Concise": [
        "Open to a quick call?",
        "15 minutes this week?",
        "Worth a chat?",
    ],
    "Casual": [
        "Want to hop on a call? No agenda — just a conversation.",
        "Down to chat? I promise it won't be a pitch deck.",
        "Coffee chat sometime? I think you'd find it interesting.",
    ],
}

FOLLOWUP_1 = {
    "Friendly": "Just bumping this up — I know things get busy. I genuinely think there's something worth exploring here. Happy to send a short brief if a call isn't ideal right now.",
    "Formal": "I am following up on my previous message. Should you have availability in the coming days, I would appreciate the opportunity to connect.",
    "Persuasive": "Wanted to follow up before the window closes — we're moving quickly on this. Happy to share specifics on a short call.",
    "Concise": "Following up — still think there's something here. Quick call?",
    "Casual": "Hey — just bumbling this back up in case it got buried. No pressure at all.",
}

FOLLOWUP_2 = {
    "Friendly": "Last note from me — I don't want to crowd your inbox. If timing ever shifts, I'd love to reconnect. Keep up the great work.",
    "Formal": "I understand you are likely managing significant demands on your time. I will close the loop on my end, though the offer remains open should circumstances change.",
    "Persuasive": "Closing the loop on my end. If priorities shift in Q3/Q4, I'm one message away.",
    "Concise": "Last one. No pressure. Reach out if this ever makes sense.",
    "Casual": "Okay, last ping — I promise. You know where to find me if timing ever works.",
}

# Fill-in templates
TECH_VARS = {
    "repo": ["rate-limiter", "distributed-cache", "query-optimizer", "event-bus", "auth-service"],
    "skill": ["distributed systems", "consensus algorithms", "query planning", "memory management", "async Rust"],
    "domain": ["backend", "infrastructure", "systems", "platform", "data"],
    "event": ["QCon", "Strange Loop", "PyCon", "KubeCon", "SREcon"],
    "tenure": ["2", "3", "4", "5"],
}
DATA_VARS = {
    "skill": ["causal inference", "Bayesian A/B testing", "supply-demand attribution", "LTV modeling", "feature stores"],
    "domain": ["ML", "data engineering", "analytics engineering", "experimentation", "recommendation"],
    "repo": ["causal-attribution", "experiment-framework", "feature-pipeline", "ml-platform"],
    "event": ["Data Council", "NeurIPS", "ICML", "Spark Summit", "dbt Coalesce"],
    "tenure": ["2", "3", "4", "5"],
}
CREATIVE_VARS = {
    "skill": ["typographic restraint", "brand consistency", "motion design", "design systems thinking", "visual storytelling"],
    "domain": ["brand identity", "design systems", "motion", "editorial design", "UX"],
    "event": ["brand campaign", "rebrand", "identity refresh", "design sprint", "product launch"],
    "tenure": ["2", "3", "4"],
}
COMMERCE_VARS = {
    "skill": ["outbound sequencing", "PLG strategy", "conversion rate optimization", "pipeline velocity", "channel attribution"],
    "domain": ["revenue", "growth", "go-to-market", "pipeline", "customer acquisition"],
    "market": ["APAC", "EMEA", "mid-market", "enterprise", "SMB"],
    "event": ["rebrand", "Series B", "product launch", "pricing shift", "market expansion"],
    "tenure": ["2", "3", "4"],
}

DOMAINS = {
    "tech": {
        "department": "Engineering",
        "industries": ["Fintech", "Dev Tools", "Cloud/Infra", "AI/ML", "SaaS/B2B"],
        "roles": [
            ("Junior Software Engineer", "junior"),
            ("Software Engineer", "mid"),
            ("Senior Software Engineer", "senior"),
            ("Staff Engineer", "principal/staff"),
            ("Principal Engineer", "principal/staff"),
            ("Engineering Manager", "manager"),
        ],
        "openers": TECH_OPENERS,
        "vars": TECH_VARS,
    },
    "data": {
        "department": "Data/ML",
        "industries": ["Data/Analytics", "AI/ML", "Fintech", "E-Commerce"],
        "roles": [
            ("Data Analyst", "mid"),
            ("Data Scientist", "mid"),
            ("Senior Data Scientist", "senior"),
            ("Data Science Lead", "senior"),
            ("ML Engineer", "mid"),
            ("Senior ML Engineer", "senior"),
            ("Head of Data", "leadership"),
        ],
        "openers": DATA_OPENERS,
        "vars": DATA_VARS,
    },
    "creative": {
        "department": "Design/Creative",
        "industries": ["Advertising", "E-Commerce", "SaaS/B2B", "Travel Tech"],
        "roles": [
            ("UX Designer", "mid"),
            ("Senior UX Designer", "senior"),
            ("Product Designer", "mid"),
            ("Senior Product Designer", "senior"),
            ("Creative Director", "leadership"),
            ("Head of Design", "leadership"),
        ],
        "openers": CREATIVE_OPENERS,
        "vars": CREATIVE_VARS,
    },
    "commerce": {
        "department": "Sales/Marketing",
        "industries": ["E-Commerce", "Fintech", "SaaS/B2B", "Travel Tech"],
        "roles": [
            ("Account Executive", "mid"),
            ("Senior Account Executive", "senior"),
            ("Head of Sales", "leadership"),
            ("Head of Growth", "leadership"),
            ("VP of Revenue", "executive"),
            ("Growth Manager", "mid"),
        ],
        "openers": COMMERCE_OPENERS,
        "vars": COMMERCE_VARS,
    },
}

COMPANIES = {
    "Fintech": ["Stripe", "Brex", "Ramp", "Plaid", "Revolut", "Wise"],
    "Dev Tools": ["Vercel", "Linear", "Netlify", "Retool", "Render"],
    "Cloud/Infra": ["Cloudflare", "Datadog", "HashiCorp", "Confluent"],
    "AI/ML": ["Anthropic", "Cohere", "Mistral", "Hugging Face", "Scale AI"],
    "SaaS/B2B": ["Notion", "Airtable", "Figma", "Intercom", "Segment"],
    "Data/Analytics": ["Databricks", "Snowflake", "dbt Labs", "Amplitude", "Mixpanel"],
    "E-Commerce": ["Shopify", "BigCommerce", "Faire", "Printful"],
    "Advertising": ["Ogilvy", "BBDO", "Wieden+Kennedy", "Droga5", "Anomaly"],
    "Travel Tech": ["Airbnb", "Booking.com", "Expedia", "Klook"],
}

NAMES = [
    "Alex Chen", "Priya Sharma", "Marcus Johnson", "Jamie Lee", "Sarah Okonkwo",
    "Rahul Gupta", "Emily Park", "David Müller", "Aisha Rahman", "Lucas Fernández",
    "Nina Ivanova", "Omar Hassan", "Mei Lin", "James Okafor", "Sophie Dubois",
    "Arjun Nair", "Keiko Tanaka", "Carlos Rivera", "Fatima Al-Amin", "Tobias Schmidt",
]


def fill_template(template: str, domain: str, company: str, role: str, seniority: str, industry: str) -> str:
    var_map = {
        "tech": TECH_VARS, "data": DATA_VARS,
        "creative": CREATIVE_VARS, "commerce": COMMERCE_VARS,
    }
    variables = var_map[domain]
    result = template
    result = result.replace("{company}", company)
    result = result.replace("{role}", role)
    result = result.replace("{industry}", industry)
    result = result.replace("{seniority}", seniority)
    for key, choices in variables.items():
        result = result.replace("{" + key + "}", random.choice(choices))
    return result


def build_subject(goal: str, tone: str, name: str, company: str, role: str, industry: str) -> str:
    first = name.split()[0]
    subjects = {
        "Hiring": [
            f"Opportunity for a {role} — worth a look",
            f"A role at [Company] — I think it fits where you're headed",
            f"Reaching out about a {role.split()[-1]} opportunity",
        ],
        "Sales": [
            f"A quick thought on {company}'s {industry} operations",
            f"How {company} could [result] without adding headcount",
            f"One idea for {company}'s {industry.lower()} team",
        ],
        "Networking": [
            f"{role} at {company} — would love to connect",
            f"Your work at {company} — a quick note",
            f"Reaching out — {industry} overlap",
        ],
    }
    return random.choice(subjects[goal])


def generate_pair(domain_key: str, goal: str, tone: str, name: str) -> dict:
    domain = DOMAINS[domain_key]
    role_tuple = random.choice(domain["roles"])
    role, seniority = role_tuple
    industry = random.choice(domain["industries"])
    company = random.choice(COMPANIES.get(industry, ["Acme Corp"]))

    opener_template = random.choice(domain["openers"])
    opener = fill_template(opener_template, domain_key, company, role, seniority, industry)

    value_template = random.choice(VALUE_PROPS[goal])
    value = fill_template(value_template, domain_key, company, role, seniority, industry)

    cta = random.choice(CTAS[tone])
    subject = build_subject(goal, tone, name, company, role, industry)

    email_body = f"{opener}\n\n{value}\n\n{cta}"
    fu1 = FOLLOWUP_1[tone]
    fu2 = FOLLOWUP_2[tone]

    lead_input = json.dumps({
        "name": name,
        "company": company,
        "role": role,
        "industry": industry,
        "department": domain["department"],
        "seniority": seniority,
        "goal": goal,
        "tone": tone,
    })

    full_output = f"Subject: {subject}\n\n{email_body}\n\n---FOLLOWUP_1---\n\nSubject: Re: {subject}\n\n{fu1}\n\n---FOLLOWUP_2---\n\nSubject: One last note — {company}\n\n{fu2}"

    return {
        "input": f"Generate a {tone.lower()} outreach email for the following lead:\n{lead_input}",
        "output": full_output,
        "metadata": {
            "domain": domain_key,
            "goal": goal,
            "tone": tone,
            "seniority": seniority,
            "industry": industry,
        },
    }


def run(count: int = 500):
    console.print(f"[bold blue]Generating {count} synthetic training pairs...[/bold blue]\n")

    domain_keys = list(DOMAINS.keys())
    goals = ["Hiring", "Sales", "Networking"]
    tones = ["Friendly", "Formal", "Persuasive", "Concise", "Casual"]

    pairs = []
    per_combo = max(1, count // (len(domain_keys) * len(goals) * len(tones)))

    for domain_key, goal, tone in iterproduct(domain_keys, goals, tones):
        for _ in range(per_combo):
            name = random.choice(NAMES)
            pair = generate_pair(domain_key, goal, tone, name)
            pairs.append(pair)

    # Pad to exact count with random combos
    while len(pairs) < count:
        domain_key = random.choice(domain_keys)
        goal = random.choice(goals)
        tone = random.choice(tones)
        name = random.choice(NAMES)
        pairs.append(generate_pair(domain_key, goal, tone, name))

    random.shuffle(pairs)
    pairs = pairs[:count]

    with open(OUTPUT_FILE, "w") as f:
        for pair in pairs:
            f.write(json.dumps(pair) + "\n")

    console.print(f"[green]Generated {len(pairs)} training pairs[/green]")
    console.print(f"Saved to {OUTPUT_FILE}")

    # Stats
    tone_counts: dict = {}
    goal_counts: dict = {}
    for p in pairs:
        t = p["metadata"]["tone"]
        g = p["metadata"]["goal"]
        tone_counts[t] = tone_counts.get(t, 0) + 1
        goal_counts[g] = goal_counts.get(g, 0) + 1

    console.print("\nBreakdown by tone:")
    for t, c in sorted(tone_counts.items()):
        console.print(f"  {t}: {c}")
    console.print("\nBreakdown by goal:")
    for g, c in sorted(goal_counts.items()):
        console.print(f"  {g}: {c}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=500)
    args = parser.parse_args()
    run(args.count)
