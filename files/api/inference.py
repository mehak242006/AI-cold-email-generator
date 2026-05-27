import sys
import json
import time
import re
from pathlib import Path
from typing import Optional

try:
    import torch
except Exception:
    torch = None

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from rich.console import Console

# Add project root to path for importing scrapers
sys.path.append(str(Path(__file__).parent.parent))

console = Console()
app = FastAPI(title="Reachly Inference API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],   # Restrict to your frontend domain in production
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Model path ─────────────────────────────────────────────────────────────────
# Points to merged model after training. Falls back to adapter if not merged.
MERGED_MODEL_PATH = "model/reachly-merged"
ADAPTER_PATH = "model/reachly-lora/final-adapter"
BASE_MODEL = "mistralai/Mistral-7B-Instruct-v0.2"

# Global model/tokenizer (loaded once on startup)
_model = None
_tokenizer = None
_model_loaded = False


class LeadInput(BaseModel):
    name: str
    company: str
    role: str
    industry: str
    goal: str = "Hiring"           # Hiring | Sales | Networking
    tone: str = "Friendly"         # Friendly | Formal | Persuasive | Concise | Casual
    seniority: Optional[str] = None
    department: Optional[str] = None
    skills: Optional[list[str]] = None
    company_stage: Optional[str] = None
    bio: Optional[str] = None
    top_repos: Optional[list[str]] = None
    context_hint: Optional[str] = None
    word_limit: Optional[int] = None


class URLInput(BaseModel):
    url: str                        # LinkedIn or GitHub URL
    goal: str = "Hiring"
    tone: str = "Friendly"
    word_limit: Optional[int] = None


class EmailOutput(BaseModel):
    subject: str
    cold_email: str
    followup_1: str
    followup_2: str
    followup_1_subject: str
    followup_2_subject: str
    model_used: str
    generation_time_ms: int


class ExtractedProfileOutput(BaseModel):
    name: str
    company: str
    role: str
    industry: str
    source: str
    bio: Optional[str] = None
    context_hint: Optional[str] = None


# ── Model loading ──────────────────────────────────────────────────────────────

def load_model():
    global _model, _tokenizer, _model_loaded

    if torch is None:
        console.print("[yellow]Torch is unavailable — using rule-based generation.[/yellow]")
        _model_loaded = False
        return

    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except Exception as e:
        console.print(f"[yellow]Transformers unavailable ({e}) — using rule-based generation.[/yellow]")
        _model_loaded = False
        return

    # Try merged model first, then adapter, then fall back to base
    if Path(MERGED_MODEL_PATH).exists():
        model_path = MERGED_MODEL_PATH
        console.print(f"Loading merged model from {model_path}")
    elif Path(ADAPTER_PATH).exists():
        from peft import PeftModel
        console.print(f"Loading base + LoRA adapter from {ADAPTER_PATH}")
        _tokenizer = AutoTokenizer.from_pretrained(ADAPTER_PATH)
        base = AutoModelForCausalLM.from_pretrained(
            BASE_MODEL,
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
            device_map="auto" if torch.cuda.is_available() else None,
        )
        _model = PeftModel.from_pretrained(base, ADAPTER_PATH)
        _model.eval()
        _model_loaded = True
        console.print("[green]Model loaded (LoRA adapter)[/green]")
        return
    else:
        # No trained model yet — use rule-based fallback
        console.print("[yellow]No trained model found — using rule-based generation.[/yellow]")
        console.print("Run model/train.py to train the fine-tuned model.")
        _model_loaded = False
        return

    _tokenizer = AutoTokenizer.from_pretrained(model_path)
    _model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device_map="auto" if torch.cuda.is_available() else None,
    )
    _model.eval()
    _model_loaded = True
    console.print("[green]Fine-tuned model loaded[/green]")


@app.on_event("startup")
async def startup():
    console.print("[bold blue]Reachly Inference API starting...[/bold blue]")
    load_model()


# ── Generation ─────────────────────────────────────────────────────────────────

def generate_with_model(prompt: str) -> str:
    """Run inference with the fine-tuned model."""
    if torch is None:
        raise RuntimeError("Torch is not available for model inference.")

    inputs = _tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512)
    if torch.cuda.is_available():
        inputs = {k: v.cuda() for k, v in inputs.items()}

    with torch.no_grad():
        outputs = _model.generate(
            **inputs,
            max_new_tokens=600,
            temperature=0.75,
            top_p=0.9,
            do_sample=True,
            pad_token_id=_tokenizer.eos_token_id,
            repetition_penalty=1.1,
        )

    # Decode only the newly generated tokens
    input_len = inputs["input_ids"].shape[1]
    new_tokens = outputs[0][input_len:]
    return _tokenizer.decode(new_tokens, skip_special_tokens=True)


def _count_words(text: str) -> int:
    return len(re.findall(r"\b\w+\b", text or ""))


def _trim_to_words(text: str, max_words: int) -> str:
    words = re.findall(r"\S+", text or "")
    if len(words) <= max_words:
        return text.strip()
    trimmed = " ".join(words[:max_words]).rstrip(" ,;:")
    if trimmed and trimmed[-1] not in ".!?":
        trimmed += "."
    return trimmed


def _normalize_word_target(word_limit: Optional[int]) -> int:
    # Default target is the midpoint of the requested 80-90 range.
    if word_limit is None:
        return 85
    return max(40, min(250, int(word_limit)))


def _fit_email_length(cold_email: str, lead: LeadInput, target_words: int) -> str:
    # Keep generated copy close to the desired size while preserving structure.
    min_words = max(40, target_words - 5)
    max_words = target_words + 5
    email = (cold_email or "").strip()
    wc = _count_words(email)

    if wc > max_words:
        return _trim_to_words(email, max_words)

    if wc >= min_words:
        return email

    bridge = {
        "Hiring": "The role needs someone who can own outcomes, collaborate across functions, and move quickly without losing quality.",
        "Sales": "We focus on practical wins your team can see quickly, with clear metrics and minimal disruption to your current workflow.",
        "Networking": "Even a short conversation could surface useful overlap, and if timing is not right now I am still happy to stay connected.",
    }.get(lead.goal, "I think there is meaningful overlap worth exploring in a short conversation.")

    closer = {
        "Formal": "If this is relevant, I would value a brief call next week.",
        "Concise": "Open to a quick call next week?",
        "Casual": "If you are up for it, we can grab 15 minutes next week.",
    }.get(lead.tone, "If this sounds relevant, would a short call next week work?")

    additions = [bridge, closer]
    for add in additions:
        if _count_words(email) >= min_words:
            break
        if add and add not in email:
            email = f"{email}\n\n{add}".strip()

    if _count_words(email) > max_words:
        return _trim_to_words(email, max_words)
    return email


def _fit_followup_length(followup: str, lead: LeadInput, target_words: int, step: int) -> str:
    # Keep follow-ups meaningfully detailed while still shorter than cold email.
    ratio = 0.72 if step == 1 else 0.6
    follow_target = max(24, int(round(target_words * ratio)))
    min_words = max(22, follow_target - 5)
    max_words = min(max(28, target_words - 2), follow_target + 6)

    text = (followup or "").strip()
    wc = _count_words(text)

    if wc > max_words:
        return _trim_to_words(text, max_words)
    if wc >= min_words:
        return text

    bridge = {
        "Hiring": "I can share a concise role brief, interview structure, and why this team scope matters right now.",
        "Sales": "If useful, I can send a short breakdown of expected rollout steps, timeline, and measurable outcomes.",
        "Networking": "I would be glad to share context on what I am building and hear where your priorities are this quarter.",
    }.get(lead.goal, "Happy to share more context if that would be useful.")

    closer = {
        "Formal": "If this is relevant, I would value a brief call next week.",
        "Concise": "Open to a short call next week?",
        "Casual": "If you are open to it, we can do a quick 15-minute chat.",
    }.get(lead.tone, "If this sounds relevant, would a short call next week work?")

    if step == 2:
        bridge = "I will close the loop for now, but I am happy to reconnect whenever timing is better on your side."

    additions = [bridge, closer]
    for add in additions:
        if _count_words(text) >= min_words:
            break
        if add and add not in text:
            text = f"{text}\n\n{add}".strip()

    if _count_words(text) > max_words:
        return _trim_to_words(text, max_words)
    return text


def rule_based_fallback(lead: LeadInput) -> dict:
    """
    Rule-based generation for when the model isn't trained yet.
    Uses domain-specific templates conditioned on lead signals.
    Replace this with model inference once trained.
    """
    name_first = lead.name.split()[0] if lead.name else "there"
    company = lead.company
    role = lead.role
    industry = lead.industry
    tone = lead.tone
    goal = lead.goal

    # Opener based on available signals
    if lead.top_repos:
        opener = f"I came across your {lead.top_repos[0]} project — the work there reflects exactly the kind of engineering depth we look for."
    elif lead.bio:
        opener = f"Your background — {lead.bio[:80].rstrip()} — made me want to reach out directly."
    elif lead.context_hint:
        opener = f"I noticed {lead.context_hint} — that made you stand out in my research."
    elif lead.company_stage:
        opener = f"The trajectory at {company} — especially given the {lead.company_stage} stage — is exactly the kind of environment we're interested in."
    elif lead.skills:
        opener = f"Your depth in {', '.join(lead.skills[:2])} at {company} is exactly the combination we rarely find."
    else:
        opener = f"Your work as {role} at {company} in the {industry} space made me want to reach out."

    sal = {
        "Friendly": f"Hope your week is off to a great start, {name_first}!",
        "Formal": f"Dear {name_first},",
        "Persuasive": f"Hi {name_first} — I'll get straight to the point.",
        "Concise": f"Hi {name_first},",
        "Casual": f"Hey {name_first} —",
    }.get(tone, f"Hi {name_first},")

    vp = {
        "Hiring": f"I'm building out a {industry} team and looking for someone who's already operated at the level your experience suggests — ownership of hard problems end-to-end, not just execution.",
        "Sales": f"We work with {industry} teams to solve the exact kind of {role.split()[-1].lower()}-adjacent challenges that surface at your stage. Results are measurable and fast.",
        "Networking": f"I'm working on something in the {industry} space and think there's genuine overlap with your work at {company}. A 20-minute conversation could be valuable.",
    }.get(goal, "I'd love to explore whether there's something worth discussing.")

    cta = {
        "Friendly": "Would a 20-minute call this week work for you?",
        "Formal": "I would welcome the opportunity to connect at your earliest convenience.",
        "Persuasive": "Worth 15 minutes? I'll bring specifics — no slides.",
        "Concise": "Open to a quick call?",
        "Casual": "Want to chat? No agenda — just a conversation.",
    }.get(tone, "Would you be open to a quick call?")

    subject = {
        "Hiring": f"Opportunity for a {role} — worth a look",
        "Sales": f"A quick idea for {company}'s {industry} team",
        "Networking": f"{role} at {company} — reaching out",
    }.get(goal, f"Reaching out — {company}")

    fu1 = {
        "Friendly": f"Just bumping this up in case it got buried — I know things get busy. Genuinely think there's something here.",
        "Formal": "I am following up on my previous message. I remain interested in connecting at your convenience.",
        "Persuasive": "Wanted to follow up before things get busier. Happy to share specifics on a short call.",
        "Concise": "Following up. Still interested. Quick call?",
        "Casual": "Just bubbling this back up. No pressure at all.",
    }.get(tone, "Following up on my earlier note.")

    fu2 = {
        "Friendly": f"Last note from me, {name_first} — I don't want to crowd your inbox. If timing ever shifts, I'd love to reconnect.",
        "Formal": "I will close the loop on my end. The offer remains open should circumstances change.",
        "Persuasive": "Closing the loop — if priorities shift, I'm one message away.",
        "Concise": "Last one. No pressure.",
        "Casual": "Okay, last ping — you know where to find me.",
    }.get(tone, "Last note from me — reach out whenever timing works.")

    cold_email = f"{sal}\n\n{opener}\n\n{vp}\n\n{cta}"

    return {
        "subject": subject,
        "cold_email": cold_email,
        "followup_1_subject": f"Re: {subject}",
        "followup_1": fu1,
        "followup_2_subject": f"One last note — {company}",
        "followup_2": fu2,
    }


def parse_model_output(raw: str, lead: LeadInput) -> dict:
    """
    Parse the model's raw output back into structured fields.
    The model is trained to output in a known format (Subject: ..., ---FOLLOWUP_1---).
    """
    parts = raw.split("---FOLLOWUP_1---")
    cold_part = parts[0].strip()
    fu1_part = parts[1].strip() if len(parts) > 1 else ""
    fu2_raw = fu1_part.split("---FOLLOWUP_2---")
    fu1_text = fu2_raw[0].strip()
    fu2_text = fu2_raw[1].strip() if len(fu2_raw) > 1 else ""

    def split_subject(text: str) -> tuple[str, str]:
        lines = text.strip().split("\n", 2)
        subject = ""
        body = text
        for i, line in enumerate(lines):
            if line.lower().startswith("subject:"):
                subject = line[8:].strip()
                body = "\n".join(lines[i + 1:]).strip()
                break
        return subject, body

    subj, body = split_subject(cold_part)
    fu1_subj, fu1_body = split_subject(fu1_text)
    fu2_subj, fu2_body = split_subject(fu2_text)

    # Fallback subject if model didn't follow format
    if not subj:
        subj = f"Reaching out — {lead.role} at {lead.company}"

    return {
        "subject": subj,
        "cold_email": body or cold_part,
        "followup_1_subject": fu1_subj or f"Re: {subj}",
        "followup_1": fu1_body or fu1_text,
        "followup_2_subject": fu2_subj or f"One last note — {lead.company}",
        "followup_2": fu2_body or fu2_text,
    }


# ── Endpoints ──────────────────────────────────────────────────────────────────

@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_loaded": _model_loaded,
        "model_path": MERGED_MODEL_PATH if Path(MERGED_MODEL_PATH).exists() else ADAPTER_PATH,
        "device": "cuda" if (torch is not None and torch.cuda.is_available()) else "cpu",
    }


@app.post("/generate-email", response_model=EmailOutput)
def generate_email(lead: LeadInput):
    start = time.time()
    target_words = _normalize_word_target(lead.word_limit)
    followup_1_target = max(30, int(round(target_words * 0.72)))
    followup_2_target = max(26, int(round(target_words * 0.6)))

    if _model_loaded and _model is not None:
        # Use fine-tuned model
        prompt = (
            f"<s>[INST] Generate a {lead.tone.lower()} outreach email for the following lead:\n"
            f"{json.dumps(lead.model_dump(exclude_none=True))}\n\nGoal: {lead.goal}\nTone: {lead.tone} [/INST]"
        )
        prompt = (
            f"{prompt[:-7]}\n"
            f"Cold email body length target: about {target_words} words "
            f"(acceptable range {max(40, target_words - 5)}-{target_words + 5}). "
            f"Follow-up 1 target: about {followup_1_target} words. "
            f"Follow-up 2 target: about {followup_2_target} words. "
            f"Each follow-up should be shorter than the cold email but still include clear value and a CTA. [/INST]"
        )
        try:
            raw_output = generate_with_model(prompt)
            parsed = parse_model_output(raw_output, lead)
            model_used = "reachly-finetuned"
        except Exception as e:
            console.print(f"[yellow]Model inference failed: {e} — falling back[/yellow]")
            parsed = rule_based_fallback(lead)
            model_used = "rule-based-fallback"
    else:
        # Rule-based fallback (pre-training)
        parsed = rule_based_fallback(lead)
        model_used = "rule-based-fallback"

    parsed["cold_email"] = _fit_email_length(parsed["cold_email"], lead, target_words)
    parsed["followup_1"] = _fit_followup_length(parsed["followup_1"], lead, target_words, step=1)
    parsed["followup_2"] = _fit_followup_length(parsed["followup_2"], lead, target_words, step=2)

    elapsed_ms = int((time.time() - start) * 1000)

    return EmailOutput(
        subject=parsed["subject"],
        cold_email=parsed["cold_email"],
        followup_1=parsed["followup_1"],
        followup_2=parsed["followup_2"],
        followup_1_subject=parsed["followup_1_subject"],
        followup_2_subject=parsed["followup_2_subject"],
        model_used=model_used,
        generation_time_ms=elapsed_ms,
    )


@app.post("/generate-from-url", response_model=EmailOutput)
def generate_from_url(payload: URLInput):
    """
    Scrape a LinkedIn or GitHub URL, extract lead signals, then generate.
    This is the full end-to-end pipeline.
    """
    lead = _lead_from_url(payload)

    return generate_email(lead)


@app.post("/extract-profile-from-url", response_model=ExtractedProfileOutput)
def extract_profile_from_url(payload: URLInput):
    """Extract lead profile fields from a supported URL without generating email."""
    lead = _lead_from_url(payload)
    source = "github" if "github.com" in payload.url.lower() else "linkedin"
    return ExtractedProfileOutput(
        name=lead.name,
        company=lead.company,
        role=lead.role,
        industry=lead.industry,
        source=source,
        bio=lead.bio,
        context_hint=lead.context_hint,
    )


def _lead_from_url(payload: URLInput) -> LeadInput:
    url = payload.url.lower()
    if "github.com" in url:
        return scrape_github_url(payload.url, payload.goal, payload.tone, payload.word_limit)
    if "linkedin.com" in url:
        return scrape_linkedin_url(payload.url, payload.goal, payload.tone, payload.word_limit)
    raise HTTPException(
        status_code=400,
        detail="URL must be a LinkedIn or GitHub profile URL."
    )


def scrape_github_url(url: str, goal: str, tone: str, word_limit: Optional[int] = None) -> LeadInput:
    """Extract username from GitHub URL and scrape via API."""
    import requests as req
    import os
    from urllib.parse import urlparse

    parsed = urlparse(url.strip())
    path_parts = [p for p in parsed.path.split("/") if p]
    if not path_parts:
        raise HTTPException(status_code=400, detail="GitHub profile URL is invalid.")

    reserved = {
        "settings", "notifications", "orgs", "organizations", "site",
        "topics", "explore", "marketplace", "apps", "features",
        "enterprise", "login", "join",
    }
    username = path_parts[0]
    if username.lower() in reserved:
        raise HTTPException(status_code=400, detail="GitHub profile URL is invalid.")

    token = os.getenv("GITHUB_TOKEN", "")
    headers = {"Authorization": f"token {token}"} if token else {}

    resp = req.get(f"https://api.github.com/users/{username}", headers=headers, timeout=10)
    if resp.status_code != 200:
        raise HTTPException(status_code=404, detail=f"GitHub user '{username}' not found.")

    profile = resp.json()
    repos_resp = req.get(
        f"https://api.github.com/users/{username}/repos",
        headers=headers,
        params={"sort": "stars", "per_page": 5},
        timeout=10
    )
    repos = repos_resp.json() if repos_resp.status_code == 200 else []
    top_repos = [r["name"] for r in repos if not r.get("fork")][:3]
    top_langs = [r.get("language") for r in repos if r.get("language")]
    top_lang = max(set(top_langs), key=top_langs.count) if top_langs else None

    return LeadInput(
        name=profile.get("name") or username,
        company=(profile.get("company") or "").lstrip("@").strip() or "Independent",
        role=f"Software Engineer",
        industry="Technology",
        goal=goal,
        tone=tone,
        word_limit=word_limit,
        bio=profile.get("bio") or None,
        top_repos=top_repos or None,
        skills=[top_lang] if top_lang else None,
    )


def scrape_linkedin_url(url: str, goal: str, tone: str, word_limit: Optional[int] = None) -> LeadInput:
    """
    LinkedIn extraction with best-effort public metadata parsing.
    This uses only publicly available page metadata + optional local export enrichment.
    """
    from urllib.parse import urlparse, unquote
    import requests as req
    from bs4 import BeautifulSoup

    parsed = urlparse(url.strip())
    parts = [p for p in parsed.path.split("/") if p]
    if len(parts) < 2 or parts[0].lower() != "in":
        raise HTTPException(
            status_code=400,
            detail="LinkedIn URL must look like linkedin.com/in/<profile>."
        )

    slug = unquote(parts[1]).strip().strip("/")
    if not slug:
        raise HTTPException(status_code=400, detail="LinkedIn profile URL is invalid.")

    slug_clean = re.sub(r"[^A-Za-z\-\s]", " ", slug).replace("-", " ")
    name = re.sub(r"\s+", " ", slug_clean).strip().title() or slug

    company = "Independent"
    role = "Professional"
    industry = "Business"
    seniority = None
    department = None
    bio = None
    context_fragments = []

    def _clean_text(text: str) -> str:
        return re.sub(r"\s+", " ", (text or "")).strip(" -|\n\t")

    def _extract_headline_signals(headline_text: str):
        nonlocal role, company, bio
        text = _clean_text(headline_text)
        if not text:
            return

        # Common LinkedIn style: "Role at Company"
        m = re.search(r"([^|\-]{3,120}?)\s+at\s+([^|\-]{2,120})", text, flags=re.IGNORECASE)
        if m:
            maybe_role = _clean_text(m.group(1))
            maybe_company = _clean_text(m.group(2))
            if maybe_role and len(maybe_role) > 2:
                role = maybe_role
            if maybe_company and len(maybe_company) > 1:
                company = maybe_company

        if not bio:
            bio = text[:280]

        # Keep a focused experience sentence for email grounding.
        if text and text.lower() not in [f.lower() for f in context_fragments]:
            context_fragments.append(text)

    def _infer_industry(text_blob: str) -> str:
        t = (text_blob or "").lower()
        if any(k in t for k in ["fintech", "bank", "payments", "finance", "capital", "risk"]):
            return "Fintech"
        if any(k in t for k in ["ecommerce", "e-commerce", "retail", "marketplace", "shop"]):
            return "E-Commerce"
        if any(k in t for k in ["health", "clinical", "medical", "pharma", "biotech"]):
            return "Healthcare"
        if any(k in t for k in ["ai", "ml", "machine learning", "llm", "data science"]):
            return "AI/ML"
        if any(k in t for k in ["analytics", "data", "insights", "bi "]):
            return "Data/Analytics"
        if any(k in t for k in ["sales", "revenue", "growth", "marketing", "gtm"]):
            return "Sales/Marketing"
        if any(k in t for k in ["software", "engineering", "developer", "platform", "cloud"]):
            return "Technology"
        return "Business"

    def _infer_seniority(role_text: str) -> Optional[str]:
        r = (role_text or "").lower()
        if any(k in r for k in ["chief", "ceo", "cto", "cfo", "vp", "vice president", "director", "head"]):
            return "executive"
        if any(k in r for k in ["principal", "staff", "distinguished"]):
            return "principal/staff"
        if any(k in r for k in ["senior", "lead", "manager", "sr"]):
            return "senior"
        if any(k in r for k in ["junior", "associate", "intern", "entry", "jr"]):
            return "junior"
        return None

    def _infer_department(role_text: str) -> Optional[str]:
        r = (role_text or "").lower()
        if any(k in r for k in ["engineer", "developer", "devops", "architect", "backend", "frontend"]):
            return "Engineering"
        if any(k in r for k in ["data", "ml", "ai", "analytics", "scientist"]):
            return "Data/ML"
        if any(k in r for k in ["design", "ux", "ui", "creative", "brand"]):
            return "Design/Creative"
        if any(k in r for k in ["product", "pm", "program manager"]):
            return "Product"
        if any(k in r for k in ["sales", "marketing", "growth", "account"]):
            return "Sales/Marketing"
        return None

    # 1) Best-effort public page metadata extraction.
    try:
        resp = req.get(
            url,
            timeout=10,
            headers={
                "User-Agent": (
                    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                    "AppleWebKit/537.36 (KHTML, like Gecko) "
                    "Chrome/124.0.0.0 Safari/537.36"
                )
            },
        )
        if resp.ok and resp.text:
            soup = BeautifulSoup(resp.text, "html.parser")

            title = _clean_text(soup.title.get_text(" ")) if soup.title else ""
            og_title_tag = soup.find("meta", attrs={"property": "og:title"})
            og_desc_tag = soup.find("meta", attrs={"property": "og:description"})
            og_title = _clean_text(og_title_tag.get("content", "")) if og_title_tag else ""
            og_desc = _clean_text(og_desc_tag.get("content", "")) if og_desc_tag else ""

            # Name can often be read from title/og:title when public metadata is available.
            for candidate in [og_title, title]:
                if not candidate:
                    continue
                candidate = re.sub(r"\s*\|\s*LinkedIn.*$", "", candidate, flags=re.IGNORECASE)
                candidate = re.sub(r"\s*-\s*LinkedIn.*$", "", candidate, flags=re.IGNORECASE)
                if len(candidate.split()) >= 2 and len(candidate) <= 80:
                    if name.lower() in candidate.lower() or len(candidate.split()) <= 4:
                        name = candidate
                        break

            for snippet in [og_desc, title, og_title]:
                if snippet:
                    _extract_headline_signals(snippet)

            # LinkedIn embeds JSON-LD on some public pages.
            for script in soup.find_all("script", attrs={"type": "application/ld+json"}):
                raw = (script.string or script.get_text("", strip=True) or "").strip()
                if not raw:
                    continue
                try:
                    data = json.loads(raw)
                except Exception:
                    continue
                payloads = data if isinstance(data, list) else [data]
                for item in payloads:
                    if not isinstance(item, dict):
                        continue
                    item_name = _clean_text(str(item.get("name") or ""))
                    if item_name and len(item_name.split()) >= 2:
                        name = item_name
                    headline = _clean_text(str(item.get("description") or ""))
                    if headline:
                        _extract_headline_signals(headline)
    except Exception:
        # Keep graceful fallback path if LinkedIn blocks or metadata is unavailable.
        pass

    # 2) Optional local enrichment from parsed LinkedIn export if available.
    try:
        local_path = Path("data/raw/linkedin_profiles.json")
        if local_path.exists():
            profiles = json.loads(local_path.read_text(encoding="utf-8"))
            if isinstance(profiles, list):
                name_norm = re.sub(r"[^a-z]", "", name.lower())
                for p in profiles:
                    if not isinstance(p, dict):
                        continue
                    p_name = str(p.get("name") or "")
                    p_norm = re.sub(r"[^a-z]", "", p_name.lower())
                    if name_norm and p_norm and (name_norm == p_norm or name_norm in p_norm or p_norm in name_norm):
                        role = str(p.get("role") or role).strip() or role
                        company = str(p.get("company") or company).strip() or company
                        industry = str(p.get("industry") or industry).strip() or industry
                        seniority = str(p.get("seniority") or seniority).strip() or seniority
                        department = str(p.get("department") or department).strip() or department
                        connected_on = str(p.get("connected_on") or "").strip()
                        context_fragments.append(f"Experience: {role} at {company}")
                        if connected_on:
                            context_fragments.append(f"Connected on: {connected_on}")
                        break
    except Exception:
        pass

    # 3) Final normalization/inference.
    role = role or "Professional"
    company = company or "Independent"
    industry = industry or _infer_industry(" ".join([role, company, bio or "", " ".join(context_fragments)]))
    seniority = seniority or _infer_seniority(role)
    department = department or _infer_department(role)

    unique_context = []
    seen = set()
    for frag in context_fragments:
        key = frag.lower().strip()
        if key and key not in seen:
            seen.add(key)
            unique_context.append(frag)

    context_hint = " | ".join(unique_context[:3]) if unique_context else "Profile details inferred from LinkedIn metadata"

    return LeadInput(
        name=name,
        company=company,
        role=role,
        industry=industry,
        goal=goal,
        tone=tone,
        word_limit=word_limit,
        seniority=seniority,
        department=department,
        bio=bio,
        context_hint=context_hint,
    )


# ── Dev runner ─────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api.inference:app", host="0.0.0.0", port=8000, reload=True)
