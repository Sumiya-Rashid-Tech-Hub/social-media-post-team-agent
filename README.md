# Social Media Post Team

Module 13 multi-agent systems assignment using LangChain, LangGraph, Groq, and Streamlit.

## Files

- `social_media_post_team.py` — Streamlit social media post team (run with `streamlit run social_media_post_team.py`).
- `WORKFLOW_BLUEPRINT.md` — social media agents, workflow, and safety notes.
- `AGENTS_BLUEPRINT.md` — detailed agent catalog with tools, costs, and mode comparison.
- `requirements.txt` — Python dependencies.
- `.env.example` — environment variable template.

## Setup

Install the dependencies and set your Groq API key:

```bash
pip install -r requirements.txt
```

Copy `.env.example` to `.env`, add your own `GROQ_API_KEY`, and start the UI:

```bash
streamlit run social_media_post_team.py
```

The workflow is Supervisor → Brief & Audience Planner → Researcher → Fact-Check Agent → Writer → Platform Formatter → Reviewer. Once a post is approved, four companion agents run: Hashtag & Keyword Strategist, Hook & CTA Optimizer, Publishing Advisor, and Visual Prompt Agent (the latter only when the visual option is enabled). The Reviewer can request one revision; drafts without an explicit approval are not marked ready to publish. The Researcher uses public web search and can scrape user-provided or search-result URLs.

Web content is untrusted input. Scraping is limited to public HTTP(S) HTML/text pages; private/local addresses and redirects are blocked. Respect each website's terms and access policies. Model-generated research and posts still need human judgment before publication.
