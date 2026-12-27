# Job application agents

A small team of agents that helps with one job application. One agent tailors the resume, another prepares a briefing on the company, and a lead agent combines both into one answer.

I learned this in LangChain Academy's [Introduction to Deep Agents](https://academy.langchain.com/courses/foundation-introduction-to-deepagents) course and did this project as my homework for the module on subagents. The course gave the exercise and the pattern for separate notes folders. The topic, the two specialists and their prompts are specific to this project.

## How it works

```mermaid
flowchart TD
    you[Your background and the job] --> lead[Lead agent]
    lead --> tailor[Resume tailor]
    lead --> research[Company researcher]
    tailor -.-> n1[(own notes)]
    research -.-> n2[(own notes)]
    tailor --> lead
    research --> lead
    lead --> answer[Tailored bullets and interview advice]
```

| Agent | Job | Files it can use |
|---|---|---|
| Lead agent | Delegates and combines the answers | Everything except the notes |
| Resume tailor | Rewrites the bullets, lists missing keywords, suggests cuts | Its own notes folder |
| Company researcher | Explains the company's priorities and suggests interview questions | Its own notes folder |

- **Separate notes:** each specialist can only open its own folder. This is enforced by file permissions, not only by the prompt.
- **No invented facts:** the resume tailor is told to use only what you wrote, and to leave a placeholder such as `[X%]` when a number is missing.

## Run it

You need Python 3.12 or newer, [uv](https://docs.astral.sh/uv/) and a [Google AI Studio](https://aistudio.google.com/apikey) key.

```bash
git clone https://github.com/supreetbhat/job-application-agents.git
cd job-application-agents
uv sync
cp .env.example .env   # then add your key
```

```bash
uv run python agent.py                                        # uses the example in examples/
uv run python agent.py --background me.txt --job posting.txt  # uses your own files
```

## Tests

The tests need no API key. They check that a specialist cannot write outside its folder and that the lead agent cannot read the raw notes.

```bash
uv run pytest
```

## Limits

- The company researcher has no web search. It answers from what the model already knows and marks facts that may be out of date with "verify this".
- "Do not invent facts" is an instruction to the model, so read the bullets before you use them.
