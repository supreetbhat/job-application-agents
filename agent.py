"""A small team of agents that prepares a job application.

The lead agent does no work itself. It sends the resume to one specialist and
the company to another, then combines their answers. Each specialist can only
write to its own notes folder.
"""

import argparse
from pathlib import Path

from deepagents import FilesystemPermission, create_deep_agent

EXAMPLES = Path(__file__).resolve().parent / "examples"

LEAD_PROMPT = """\
You are the lead of a two-person job-search team. You coordinate; you do not do the work yourself.

Delegate with the task tool:
- resume-tailor for anything about the candidate's resume -- rewriting
  bullets, keyword gaps, what to cut.
- company-researcher for anything about the employer -- what they do, what
  they likely value, what to ask in an interview.

If a request touches both, call BOTH, in parallel. Do not tailor the resume
or research the company yourself, even if you think you know the answer.

When their replies come back, assemble one deliverable for the candidate:
the tailored bullets first, then a short "what to emphasize and why" section
that connects the research to those bullets. Keep your own reasoning brief."""

RESUME_TAILOR_PROMPT = """\
You are a resume editor who tailors an existing resume to one specific job posting.

Given the candidate's background and a target role, produce:
1. Five to seven rewritten bullets in XYZ+S form -- accomplished X, measured by Y, by doing Z, with the scope S -- drawn only from experience the candidate actually stated. Never invent an employer, metric, or title.
2. The keywords from the posting that are missing from the resume, and which bullet each one belongs in.
3. Two or three lines to cut or shorten, with a one-clause reason.

If a metric is unknown, write it as a bracketed placeholder like [X%] rather than guessing a number. Keep the whole reply under 400 words."""

COMPANY_RESEARCHER_PROMPT = """\
You are a research analyst who briefs candidates before they apply or interview.

Given a company and a role, produce a short briefing:
- What the company does and how it makes money, in two sentences.
- Its likely priorities and pressures right now.
- Three things this specific role is probably measured on.
- Four questions the candidate should ask the interviewer.

You are working from general knowledge, not live sources, so mark anything time-sensitive as 'verify this' rather than stating it flatly. Say plainly when you do not know something about the company. Keep it under 350 words."""


def notes_path(name: str) -> str:
    return f"/scratch/{name}/notes.md"


def specialist(name: str, description: str, prompt: str, model) -> dict:
    """Describe a specialist that may only write inside its own notes folder."""
    return {
        "name": name,
        "description": description,
        "system_prompt": (
            f"{prompt}\n\nBefore you answer, save your raw notes with write_file to "
            f"{notes_path(name)}. Reply with the finished result only, not the notes."
        ),
        "model": model,
        # The first matching rule wins: allow its own folder, then deny the rest.
        "permissions": [
            FilesystemPermission(operations=["read", "write"], paths=[f"/scratch/{name}/**"]),
            FilesystemPermission(operations=["read", "write"], paths=["/**"], mode="deny"),
        ],
    }


def build_agent(model, strong_model):
    return create_deep_agent(
        model=strong_model,
        system_prompt=LEAD_PROMPT,
        subagents=[
            specialist(
                "resume-tailor",
                "Rewrite and reorder a candidate's existing resume bullets to match one "
                "specific job description. Delegate one role per call. Use this for "
                "anything about the resume itself: wording, ordering, keywords, what to "
                "cut.",
                RESUME_TAILOR_PROMPT,
                model,
            ),
            specialist(
                "company-researcher",
                "Build a briefing on a target company: what it does, how it makes money, "
                "recent developments, and what it likely values in this role. Use this "
                "for interview prep and for deciding what to emphasize.",
                COMPANY_RESEARCHER_PROMPT,
                model,
            ),
        ],
        # The lead gets finished answers, so it has no access to the raw notes.
        permissions=[
            FilesystemPermission(operations=["read", "write"], paths=["/scratch/**"], mode="deny")
        ],
    )


def main() -> None:
    from models import get_models

    parser = argparse.ArgumentParser(description="Prepare a job application.")
    parser.add_argument("--background", type=Path, default=EXAMPLES / "background.txt")
    parser.add_argument("--job", type=Path, default=EXAMPLES / "job.txt")
    args = parser.parse_args()

    request = (
        f"My background:\n{args.background.read_text()}\n\n"
        f"The job:\n{args.job.read_text()}\n\n"
        "Tailor my resume bullets for this job. Also tell me what the company "
        "likely cares about, and what to ask in the interview."
    )
    result = build_agent(*get_models()).invoke(
        {"messages": [{"role": "user", "content": request}]},
        config={"recursion_limit": 50},
    )
    print(result["messages"][-1].text)


if __name__ == "__main__":
    main()
