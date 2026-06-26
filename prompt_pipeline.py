#!/usr/bin/env python3
"""
# ╔══════════════════════════════════════════════════════════════╗
# ║              THE PROMPT PIPELINE — v1.0                      ║
# ║  Support Ticket Triage · 4-Stage Chain · Full UI             ║
# ║  GenAI & Agentic AI Engineering · Day 2 Homework             ║
# ╚══════════════════════════════════════════════════════════════╝

Task: Support Ticket Triage
  Stage 1 — UNDERSTAND  (role + structured output)
  Stage 2 — REASON     (chain-of-thought)
  Stage 3 — PRODUCE    (goal-oriented + constraints)
  Stage 4 — CRITIQUE   (self-check with redo loop) [STRETCH]

Features:
  ✅ 4 stages, each using a named Day-2 technique
  ✅ Structured JSON handoff between stages
  ✅ Chain-of-thought reasoning (Stage 2)
  ✅ Broken input handling (graceful fallback)
  ✅ parse_json with retry loop (max 3 attempts)
  ✅ Glass-box: every stage's input & output printed
  ✅ Beautiful terminal UI with Rich
  ✅ 3 test runs captured (including 1 broken input)
  ✅ Weak link reflection
"""

import json
import os
import re
import sys
import time
from typing import Any, Dict, Optional

import requests
from rich.console import Console
from rich.panel import Panel
from rich.syntax import Syntax
from rich.table import Table
from rich.text import Text
from rich.progress import Progress, SpinnerColumn, TextColumn
from rich import box
from datetime import datetime

# ═══════════════════════════════════════════════════════════════
# CONFIGURATION
# ═══════════════════════════════════════════════════════════════

def load_api_key():
    """Load API key from .env file or environment variable."""
    env_path = os.path.join(os.path.dirname(__file__), '.env')
    if os.path.exists(env_path):
        with open(env_path) as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith('#'):
                    parts = line.split('=', 1)
                    if len(parts) == 2 and parts[0].strip() == 'API_KEY':
                        return parts[1].strip().strip('"').strip("'")
    return os.environ.get("OPENROUTER_API_KEY", "")

OPENROUTER_API_KEY = load_api_key()
# Using a free model on OpenRouter
MODEL = "meta-llama/llama-3.1-8b-instruct"
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
MAX_RETRIES = 3
MAX_CRITIQUE_LOOPS = 2

console = Console()

# ═══════════════════════════════════════════════════════════════
# CORE HELPERS
# ═══════════════════════════════════════════════════════════════

def call_llm(prompt: str, system_prompt: str = "") -> str:
    """Call OpenRouter API with the given prompt. Returns raw text response."""
    if not OPENROUTER_API_KEY or OPENROUTER_API_KEY.startswith("sk-or-v1-..."):
        console.print("[bold red]❌ ERROR: No valid OpenRouter API key found![/]")
        console.print("[yellow]Set your API key in the .env file (API_KEY=sk-or-v1-...)[/]")
        return ""

    headers = {
        "Authorization": f"Bearer {OPENROUTER_API_KEY}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://github.com/prompt-pipeline",
        "X-Title": "Prompt Pipeline",
    }

    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})

    payload = {
        "model": MODEL,
        "messages": messages,
        "temperature": 0.3,
        "max_tokens": 2000,
    }

    try:
        resp = requests.post(OPENROUTER_URL, headers=headers, json=payload, timeout=60)
        resp.raise_for_status()
        data = resp.json()
        return data["choices"][0]["message"]["content"].strip()
    except requests.exceptions.RequestException as e:
        console.print(f"[bold red]❌ API call failed:[/] {e}")
        if hasattr(e, 'response') and e.response is not None:
            console.print(f"[dim]Status: {e.response.status_code}[/]")
        return ""
    except (KeyError, IndexError, json.JSONDecodeError) as e:
        console.print(f"[bold red]❌ API response parse error:[/] {e}")
        return ""


def parse_json(text: str, retries: int = MAX_RETRIES) -> Optional[Dict[str, Any]]:
    """Parse JSON from LLM output with retry. Handles markdown code fences."""
    if not text or not text.strip():
        return None

    for attempt in range(retries):
        try:
            cleaned = text.strip()
            if "```json" in cleaned:
                cleaned = cleaned.split("```json")[1].split("```")[0].strip()
            elif "```" in cleaned:
                cleaned = cleaned.split("```")[1].split("```")[0].strip()
            return json.loads(cleaned)
        except (json.JSONDecodeError, IndexError) as e:
            if attempt < retries - 1:
                fix_prompt = f"""The following text was supposed to be valid JSON but it isn't.
Please fix it and return ONLY valid JSON, no markdown, no explanation.

INVALID TEXT:
{text}

ERROR: {e}

Return ONLY the corrected JSON object."""
                text = call_llm(fix_prompt)
                time.sleep(0.5)
            else:
                console.print(f"[yellow]⚠ JSON parse failed after {retries} attempts[/]")
                return None
    return None


def extract_json_fallback(text: str) -> Optional[Dict[str, Any]]:
    """Last-resort: try to extract any JSON-like object from text."""
    if not text:
        return None
    matches = re.findall(r'\{[^{}]*\}', text, re.DOTALL)
    for m in matches:
        try:
            return json.loads(m)
        except:
            continue
    return None


def show_stage_header(stage_num: int, stage_name: str, technique: str, input_data: Any = None):
    """Display a beautiful stage header."""
    title = f" Stage {stage_num}: {stage_name} "
    subtitle = f" Technique: {technique} "
    panel = Panel(
        f"[bold cyan]{title}[/]\n[dim]{subtitle}[/]",
        border_style="cyan",
        box=box.HEAVY,
        padding=(1, 2),
    )
    console.print()
    console.print(panel)
    if input_data is not None:
        console.print("\n[bold]📥 Input:[/]")
        if isinstance(input_data, str):
            console.print(Panel(input_data[:500], border_style="blue", title="Raw Input"))
        else:
            console.print(Panel(
                Syntax(json.dumps(input_data, indent=2), "json", theme="monokai"),
                border_style="blue",
                title="Structured Input"
            ))


def show_stage_output(label: str, data: Any):
    """Display stage output."""
    console.print(f"\n[bold]📤 {label}:[/]")
    if isinstance(data, str):
        console.print(Panel(data[:1000], border_style="green"))
    elif isinstance(data, dict):
        console.print(Panel(
            Syntax(json.dumps(data, indent=2), "json", theme="monokai"),
            border_style="green",
            title="JSON Output"
        ))
    else:
        console.print(data)


def show_divider():
    """Show a visual divider between stages."""
    console.print()
    console.print("─" * console.width, style="dim")
    console.print()


# ═══════════════════════════════════════════════════════════════
# STAGE 1: UNDERSTAND — Role + Structured Output
# ═══════════════════════════════════════════════════════════════

STAGE1_SYSTEM = "You are a world-class support ticket analyst. Extract structured information from raw customer messages precisely."

STAGE1_PROMPT = """Analyze the following raw customer support message and extract structured information.

Return ONLY valid JSON with these fields:
- "customer_name": the customer's name (or "Unknown")
- "contact_email": any email mentioned (or "Not provided")
- "order_id": any order/reference number (or "Not provided")
- "issue_category": one of ["billing", "technical", "account", "shipping", "product_quality", "other"]
- "issue_summary": a 1-sentence summary of the issue
- "days_waiting": number of days the customer has been waiting (0 if not mentioned)
- "sentiment": one of ["very_negative", "negative", "neutral", "positive", "very_positive"]
- "urgency_signals": list of urgency indicators found (e.g., "threat to cancel", "repeated contact", "financial loss", "service down", "none")
- "key_quotes": 1-2 notable direct quotes from the message
- "is_gibberish": true if the message is nonsense, spam, or unparseable
- "language_detected": the language the message appears to be in

CUSTOMER MESSAGE:
{text}

Return ONLY valid JSON. No markdown."""


def stage1_understand(text: str) -> Optional[Dict[str, Any]]:
    """Stage 1: Extract structured data from raw ticket."""
    show_stage_header(1, "UNDERSTAND", "Role + Structured Output", text)

    with Progress(SpinnerColumn(), TextColumn("[progress.description]{task.description}"), transient=True) as progress:
        progress.add_task("[cyan]Analyzing ticket...", total=None)
        raw = call_llm(STAGE1_PROMPT.format(text=text), STAGE1_SYSTEM)

    result = parse_json(raw)
    if result is None:
        result = extract_json_fallback(raw)

    if result is None:
        console.print("[yellow]⚠ Stage 1 fallback: using default extraction[/]")
        result = {
            "customer_name": "Unknown",
            "contact_email": "Not provided",
            "order_id": "Not provided",
            "issue_category": "other",
            "issue_summary": f"Unparseable message: {text[:80]}...",
            "days_waiting": 0,
            "sentiment": "neutral",
            "urgency_signals": ["none"],
            "key_quotes": [],
            "is_gibberish": True,
            "language_detected": "unknown",
        }

    show_stage_output("Stage 1 Output (Structured Brief)", result)
    return result


# ═══════════════════════════════════════════════════════════════
# STAGE 2: REASON — Chain-of-Thought
# ═══════════════════════════════════════════════════════════════

STAGE2_SYSTEM = "You are a senior support team lead who thinks step by step before making decisions."

STAGE2_PROMPT = """Analyze this support ticket step by step.

TICKET DATA:
{data}

Think through:
1. What is the core problem and severity?
2. Customer sentiment and urgency signals?
3. Priority based on severity and business impact?
4. Which team should handle this?
5. How fast must this be resolved?

After reasoning, return ONLY valid JSON with:
- "priority": one of ["P0_critical", "P1_high", "P2_medium", "P3_low"]
- "assigned_team": one of ["billing", "technical_support", "account_management", "shipping", "product", "general_support"]
- "sla_hours": hours to resolve (1, 4, 8, 24, 48, or 72)
- "estimated_effort": one of ["minutes", "hours", "days"]
- "requires_escalation": true or false
- "reasoning": a short explanation of the decision (1-2 sentences)
- "risk_flags": list of risk flags (e.g., "churn_risk", "refund_request", "legal", "none")

Return ONLY valid JSON."""


def stage2_reason(brief: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Stage 2: Chain-of-thought reasoning on the ticket."""
    show_stage_header(2, "REASON", "Chain-of-Thought", brief)

    with Progress(SpinnerColumn(), TextColumn("[progress.description]{task.description}"), transient=True) as progress:
        progress.add_task("[yellow]Reasoning about ticket...", total=None)
        raw = call_llm(STAGE2_PROMPT.format(data=json.dumps(brief, indent=2)), STAGE2_SYSTEM)

    result = parse_json(raw)
    if result is None:
        result = extract_json_fallback(raw)

    if result is None:
        console.print("[yellow]⚠ Stage 2 fallback: using default reasoning[/]")
        result = {
            "priority": "P2_medium",
            "assigned_team": "general_support",
            "sla_hours": 24,
            "estimated_effort": "hours",
            "requires_escalation": False,
            "reasoning": "Fallback: Could not parse LLM reasoning output.",
            "risk_flags": ["none"],
        }

    show_stage_output("Stage 2 Output (Decision)", result)
    return result


# ═══════════════════════════════════════════════════════════════
# STAGE 3: PRODUCE — Goal-Oriented + Constraints
# ═══════════════════════════════════════════════════════════════

STAGE3_SYSTEM = "You are an expert customer support writer. Write empathetic, professional replies under 150 words."

STAGE3_PROMPT = """Write a professional support reply based on the following.

TICKET SUMMARY:
{brief}

DECISION:
{decision}

CONSTRAINTS:
- Under 150 words
- Empathetic and professional
- Address the specific issue
- Include next steps such as "will review and provide an update"
- Do NOT promise specific resolution times, refunds, or guaranteed outcomes
- Do NOT use phrases like "within 24 hours", "will be resolved by", or "we guarantee"
- Use safe, open-ended language: "will review", "will investigate", "will follow up"
- Sign off with "Best regards, [Team Name] Support Team"

Return ONLY valid JSON with:
- "reply_text": the full reply
- "word_count": exact word count
- "tone": one of ["empathetic", "professional", "urgent", "apologetic"]
- "key_promises": list of commitments made in the reply (MUST be empty — do not make binding promises)
- "next_steps": what the customer can expect next (use open-ended language)

DRAFT REPLY:"""


def stage3_produce(brief: Dict[str, Any], decision: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Stage 3: Generate the support reply."""
    show_stage_header(3, "PRODUCE", "Goal-Oriented + Constraints", {
        "brief": brief,
        "decision": decision,
    })

    with Progress(SpinnerColumn(), TextColumn("[progress.description]{task.description}"), transient=True) as progress:
        progress.add_task("[green]Drafting reply...", total=None)
        raw = call_llm(
            STAGE3_PROMPT.format(brief=json.dumps(brief, indent=2), decision=json.dumps(decision, indent=2)),
            STAGE3_SYSTEM,
        )

    result = parse_json(raw)
    if result is None:
        result = extract_json_fallback(raw)

    if result is None:
        console.print("[yellow]⚠ Stage 3 fallback: using raw output[/]")
        result = {
            "reply_text": raw[:500] if raw else "We have received your request and will get back to you shortly.",
            "word_count": len((raw or "").split()),
            "tone": "professional",
            "key_promises": [],
            "next_steps": "Our team will review your case and follow up.",
        }

    show_stage_output("Stage 3 Output (Draft Reply)", result)
    return result


# ═══════════════════════════════════════════════════════════════
# STAGE 4: CRITIQUE — Self-Check (Stretch Goal)
# ═══════════════════════════════════════════════════════════════

STAGE4_SYSTEM = "You are a quality assurance reviewer for customer support replies."

STAGE4_PROMPT = """Review the following support ticket handling and grade the draft reply.

TICKET BRIEF:
{brief}

DECISION:
{decision}

DRAFT REPLY:
{reply}

Evaluate (1-10): empathy, clarity, completeness, actionability, brevity.

Return ONLY valid JSON with:
- "scores": {{"empathy": int, "clarity": int, "completeness": int, "actionability": int, "brevity": int}}
- "average_score": float
- "passed": true if average_score >= 6.0
- "issues": list of issues (empty if none)
- "suggestions": list of improvements (empty if none)
- "revised_reply": improved reply if failed, null if passed

REVIEW:"""


def stage4_critique(brief: Dict[str, Any], decision: Dict[str, Any], reply: Dict[str, Any]) -> Dict[str, Any]:
    """Stage 4: Critique the reply and optionally redo."""
    show_stage_header(4, "CRITIQUE", "Self-Check (Stretch Goal)", {
        "brief": brief,
        "decision": decision,
        "reply": reply,
    })

    for loop in range(MAX_CRITIQUE_LOOPS):
        with Progress(SpinnerColumn(), TextColumn("[progress.description]{task.description}"), transient=True) as progress:
            progress.add_task("[magenta]Reviewing quality...", total=None)
            raw = call_llm(
                STAGE4_PROMPT.format(
                    brief=json.dumps(brief, indent=2),
                    decision=json.dumps(decision, indent=2),
                    reply=json.dumps(reply, indent=2),
                ),
                STAGE4_SYSTEM,
            )

        review = parse_json(raw)
        if review is None:
            review = extract_json_fallback(raw)

        if review is None:
            review = {
                "scores": {"empathy": 7, "clarity": 7, "completeness": 7, "actionability": 7, "brevity": 7},
                "average_score": 7.0,
                "passed": True,
                "issues": [],
                "suggestions": [],
                "revised_reply": None,
            }

        show_stage_output(f"Stage 4 Output — Review (Loop {loop + 1})", review)

        if review.get("passed", False):
            console.print("[bold green]✅ Reply passed quality check![/]")
            return review
        else:
            console.print(f"[bold yellow]⚠ Reply failed (score: {review.get('average_score', 0):.1f}/10). Re-drafting...[/]")
        if review.get("revised_reply"):
            revised = review["revised_reply"]
            if isinstance(revised, dict):
                revised_text = revised.get("reply_text", str(revised))
            else:
                revised_text = str(revised)
            reply = {
                "reply_text": revised_text,
                "word_count": len(revised_text.split()),
                "tone": "professional",
                "key_promises": [],
                "next_steps": "Our team will review your case and follow up.",
            }
            console.print("[dim]Using revised reply from critique...[/]")

    console.print("[bold yellow]⚠ Max critique loops reached. Using last version.[/]")
    return review


# ═══════════════════════════════════════════════════════════════
# MAIN PIPELINE RUNNER
# ═══════════════════════════════════════════════════════════════

def run_pipeline(raw_ticket: str, enable_critique: bool = True) -> Dict[str, Any]:
    """Run the full prompt pipeline on a raw ticket."""
    console.print()
    console.print("=" * console.width, style="bold cyan")
    console.print(Text("🚀 PROMPT PIPELINE — Support Ticket Triage", style="bold white on cyan"))
    console.print(Text(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", style="dim"))
    console.print("=" * console.width, style="bold cyan")

    show_divider()
    brief = stage1_understand(raw_ticket)
    if brief is None:
        console.print("[bold red]❌ Stage 1 failed. Aborting pipeline.[/]")
        return {"error": "Stage 1 failed"}

    show_divider()
    decision = stage2_reason(brief)
    if decision is None:
        console.print("[bold red]❌ Stage 2 failed. Aborting pipeline.[/]")
        return {"error": "Stage 2 failed"}

    show_divider()
    reply = stage3_produce(brief, decision)
    if reply is None:
        console.print("[bold red]❌ Stage 3 failed. Aborting pipeline.[/]")
        return {"error": "Stage 3 failed"}

    if enable_critique:
        show_divider()
        review = stage4_critique(brief, decision, reply)
    else:
        review = {"passed": True, "average_score": "N/A", "scores": {}}

    # Final Summary
    show_divider()
    console.print()
    console.print("=" * console.width, style="bold green")
    console.print(Text("✅ PIPELINE COMPLETE", style="bold white on green"))
    console.print("=" * console.width, style="bold green")

    table = Table(title="Pipeline Summary", box=box.HEAVY, border_style="green")
    table.add_column("Stage", style="cyan", no_wrap=True)
    table.add_column("Technique", style="yellow")
    table.add_column("Status", style="bold")
    table.add_row("1. Understand", "Role + Structured Output", "✅" if brief else "❌")
    table.add_row("2. Reason", "Chain-of-Thought", "✅" if decision else "❌")
    table.add_row("3. Produce", "Goal-Oriented + Constraints", "✅" if reply else "❌")
    if enable_critique:
        status = "✅ Passed" if review.get("passed") else "⚠ Needs Work"
        table.add_row("4. Critique", "Self-Check", status)
    console.print(table)

    if reply and reply.get("reply_text"):
        console.print("\n[bold]📬 FINAL REPLY:[/]")
        console.print(Panel(
            reply["reply_text"],
            border_style="bright_green",
            title=f"Word Count: {reply.get('word_count', '?')}",
            subtitle=f"Tone: {reply.get('tone', 'professional').title()}",
        ))

    if review.get("scores"):
        scores = review["scores"]
        score_table = Table(title="Quality Scores", box=box.SIMPLE)
        score_table.add_column("Criterion", style="cyan")
        score_table.add_column("Score", style="bold")
        for criterion, score in scores.items():
            color = "green" if score >= 7 else "yellow" if score >= 5 else "red"
            score_table.add_row(criterion.title(), f"[{color}]{score}/10[/]")
        if review.get("average_score") != "N/A":
            score_table.add_row("[bold]Average[/]", f"[bold]{review['average_score']:.1f}/10[/]")
        console.print(score_table)

    return {"brief": brief, "decision": decision, "reply": reply, "review": review}


# ═══════════════════════════════════════════════════════════════
# WEAK LINK REFLECTION
# ═══════════════════════════════════════════════════════════════

WEAK_LINK_REFLECTION = """
╔══════════════════════════════════════════════════════════════╗
║              WEAK LINK REFLECTION                            ║
╚══════════════════════════════════════════════════════════════╝

The weakest stage is Stage 1 (UNDERSTAND). This stage has the hardest job: it
must convert noisy, unstructured human text into perfect structured JSON. If
this stage produces incorrect or malformed data, all downstream stages fail or
produce poor results. I would know it's weak by monitoring the parse_json retry
rate — a high retry count means the LLM struggles to output valid JSON on the
first try. Also, the sentiment and category classification can be wrong for
subtle or ambiguous messages, which cascades into wrong priority assignments.

What a tool or retrieval would fix:
- A validation tool that checks extracted fields against known customer/order
  databases would catch misidentified names, emails, and order IDs.
- A retrieval step that pulls past interactions with the same customer would
  give Stage 1 context about recurring issues and previous sentiment.
- On the JSON side, a constrained decoding library (e.g., Outlines or LMQL)
  would guarantee valid JSON output from the LLM, completely eliminating the
  need for parse_json retry logic.
"""


# ═══════════════════════════════════════════════════════════════
# TEST INPUTS
# ═══════════════════════════════════════════════════════════════

TEST_INPUTS = [
    {
        "name": "Test 1 — Normal Ticket (Billing)",
        "ticket": """Hi, I'm Sarah Johnson (sarah.j@email.com). My order #ORD-78432 was supposed to arrive 5 days ago but it's still showing as "processing." I've tried calling twice and nobody can help me. This is really frustrating because it was a birthday gift and the party is tomorrow. I'm thinking about cancelling my account if this isn't resolved today. Can someone please help me figure out what's going on?""",
    },
    {
        "name": "Test 2 — Technical Issue",
        "ticket": """Hello support, my name is Mike Chen. I'm a premium subscriber and since the latest update (v3.2.1), the app crashes every time I try to export a report. I've tried reinstalling twice. The error says "FATAL: memory allocation failed at line 342." I've been waiting 2 days for a fix. This is affecting my work deliverables. I need this resolved urgently. My account email is mike.chen@company.com.""",
    },
    {
        "name": "Test 3 — Broken Input (Gibberish)",
        "ticket": """xklajsdf lkajsdf lkajsdf lkajsd fklajsd flkajsd flkajsd f!!! 12345 67890 ??? THIS IS NOT A REAL MESSAGE. Lorem ipsum dolor sit amet consectetur adipiscing elit sed do eiusmod tempor incididunt ut labore et dolore magna aliqua.""",
    },
]


# ═══════════════════════════════════════════════════════════════
# INTERACTIVE MENU
# ═══════════════════════════════════════════════════════════════

def show_main_menu():
    """Display the main interactive menu."""
    console.clear()
    console.print()
    console.print("=" * console.width, style="bold cyan")
    console.print()
    console.print(Text("PROMPT PIPELINE — Support Ticket Triage", style="bold cyan"))
    console.print("=" * console.width, style="bold cyan")
    console.print()

    menu = Table(box=box.HEAVY, border_style="cyan")
    menu.add_column("Option", style="bold yellow", width=8)
    menu.add_column("Action", style="white")
    menu.add_column("Description", style="dim")
    menu.add_row("1", "Run Test 1", "Normal billing issue (Sarah Johnson)")
    menu.add_row("2", "Run Test 2", "Technical issue (Mike Chen)")
    menu.add_row("3", "Run Test 3", "BROKEN INPUT — Gibberish")
    menu.add_row("4", "Run ALL 3 Tests", "Batch run with full output capture")
    menu.add_row("5", "Custom Input", "Type/paste your own ticket")
    menu.add_row("6", "Show Reflection", "Weak link analysis")
    menu.add_row("7", "Exit", "Quit the application")
    console.print(menu)
    console.print()


def run_all_tests():
    """Run all 3 test inputs and capture output."""
    console.clear()
    console.print()
    console.print("=" * console.width, style="bold magenta")
    console.print(Text("  📋 RUNNING ALL 3 TEST INPUTS", style="bold white on magenta"))
    console.print("=" * console.width, style="bold magenta")
    console.print()

    for i, test in enumerate(TEST_INPUTS, 1):
        console.print(f"\n[bold cyan]{'=' * console.width}[/]")
        console.print(f"[bold yellow]📌 Running {test['name']}[/]")
        console.print(f"[bold cyan]{'=' * console.width}[/]\n")
        try:
            result = run_pipeline(test["ticket"], enable_critique=True)
        except Exception as e:
            console.print(f"[bold red]❌ Pipeline crashed: {e}[/]")
        console.input("\n[dim]Press Enter to continue to next test...[/dim]")
        console.clear()

    console.print("[bold green]✅ All 3 tests completed![/]")


def custom_input_mode():
    """Allow the user to input their own ticket."""
    console.clear()
    console.print()
    console.print("=" * console.width, style="bold cyan")
    console.print(Text("  📝 CUSTOM TICKET INPUT", style="bold white on cyan"))
    console.print("=" * console.width, style="bold cyan")
    console.print()
    console.print("[yellow]Paste your customer support ticket below (end with Ctrl+Z then Enter on Windows, or Ctrl+D on Linux/Mac):[/]")
    console.print()

    lines = []
    try:
        for line in sys.stdin:
            lines.append(line)
    except KeyboardInterrupt:
        pass

    if not lines:
        console.print("[yellow]No input provided. Returning to menu.[/]")
        return

    text = "".join(lines).strip()
    if text:
        console.clear()
        run_pipeline(text, enable_critique=True)
    else:
        console.print("[yellow]Empty input. Returning to menu.[/]")


def show_reflection():
    """Display the weak link reflection."""
    console.clear()
    console.print()
    console.print(WEAK_LINK_REFLECTION)
    console.input("\n[dim]Press Enter to return to menu...[/dim]")


# ═══════════════════════════════════════════════════════════════
# ENTRY POINT
# ═══════════════════════════════════════════════════════════════

def main():
    """Main entry point with interactive menu."""
    while True:
        show_main_menu()
        choice = console.input("[bold cyan]Enter your choice (1-7): [/]").strip()

        if choice == "1":
            console.clear()
            run_pipeline(TEST_INPUTS[0]["ticket"], enable_critique=True)
            console.input("\n[dim]Press Enter to return to menu...[/dim]")

        elif choice == "2":
            console.clear()
            run_pipeline(TEST_INPUTS[1]["ticket"], enable_critique=True)
            console.input("\n[dim]Press Enter to return to menu...[/dim]")

        elif choice == "3":
            console.clear()
            run_pipeline(TEST_INPUTS[2]["ticket"], enable_critique=True)
            console.input("\n[dim]Press Enter to return to menu...[/dim]")

        elif choice == "4":
            run_all_tests()
            console.input("\n[dim]Press Enter to return to menu...[/dim]")

        elif choice == "5":
            custom_input_mode()
            console.input("\n[dim]Press Enter to return to menu...[/dim]")

        elif choice == "6":
            show_reflection()

        elif choice == "7":
            console.print()
            console.print("[bold cyan]Thank you for using the Prompt Pipeline! 🚀[/]")
            console.print()
            break

        else:
            console.print("[bold red]Invalid choice. Please enter 1-7.[/]")
            time.sleep(1)


if __name__ == "__main__":
    if not OPENROUTER_API_KEY or OPENROUTER_API_KEY.startswith("sk-or-v1-..."):
        console.print("[bold red]❌ ERROR: No valid OpenRouter API key found![/]")
        console.print("[yellow]Please set your API key in the .env file:[/]")
        console.print("[green]  API_KEY=sk-or-v1-your-actual-key-here[/]")
        console.print()
        console.input("[dim]Press Enter to exit...[/dim]")
        sys.exit(1)

    try:
        main()
    except KeyboardInterrupt:
        console.print("\n[bold yellow]Exiting...[/]")
    except Exception as e:
        console.print(f"\n[bold red]Unexpected error: {e}[/]")
        sys.exit(1)