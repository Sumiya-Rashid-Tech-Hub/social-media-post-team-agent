# AGENTS_BLUEPRINT — Social Media Post Team

Every agent has exactly **one job**. Agents are LangChain `create_agent` instances
(ReAct loops) orchestrated by a Supervisor via the `run_social_media_workflow` tool.
Each agent invocation costs at least 1 LLM request; agents with tools can cost more
(one extra request per tool round-trip, capped by `recursion_limit=10`).

## Pipeline agents

| Agent | One clear job | Tools | Runs when |
|---|---|---|---|
| Supervisor Agent | Understand the request, call `run_social_media_workflow`, relay the result | `run_social_media_workflow` | Always (1 request) |
| Brief & Audience Planner | Turn the request into a structured brief (goal, audience, tone, CTA) | `get_brief_fields` | Full mode only |
| Researcher | Find current info via web search + page scraping, cite source URLs | `search_web`, `scrape_web_page` | Full mode only — **most expensive agent** (tool loop) |
| Fact-Check Agent | Label research claims supported / weakly supported / unsupported | `inspect_evidence` | Full mode only |
| Writer | Draft one post from the brief + verified facts only | none | Both modes |
| Platform Formatter | Adapt the draft to platform conventions | `get_platform_guidelines` | Full mode only |
| Reviewer | Final gate: check requirements + fact support; output `STATUS: APPROVED` or `STATUS: REVISION_REQUIRED` | `measure_draft` | Both modes (may run twice if revision needed) |

## Post-approval agents (full mode, approved posts only)

| Agent | One clear job | Tools |
|---|---|---|
| Hashtag & Keyword Strategist | Propose a platform-appropriate hashtag set | `get_hashtag_rules` |
| Hook & CTA Optimizer | Suggest hook/CTA variants (never rewrites the post) | `get_hook_frameworks` |
| Publishing Advisor | Recommend timing, format, repurposing | `get_publishing_tips` |
| Visual Concept Agent | Suggest optional media concept + alt text | `get_visual_guidance` |
| Visual Prompt Agent | Convert the concept into an image-gen prompt + alt text | `get_visual_guidance`, `get_image_prompt_template` |

## Cost per post (Groq free tier ≈ 100 requests/day per model)

- **Full team**: ~12-20 requests — the Researcher tool loop and the 5 post-approval agents are the main cost.
- **Quick draft**: ~3 requests (Supervisor + Writer + Reviewer), +1 if a revision is needed.

## Token-saving rules already applied

- **Recommended models**: `openai/gpt-oss-20b` for Quick mode (higher token limits), `qwen/qwen3.8-27b` for Full mode (better tool-calling but 7000 ITPM limit).
- Quick mode is the default to avoid ITPM limits; it runs planner → writer → reviewer only (~3 requests).
- Full mode adds research, fact-checking, formatting, and post-approval agents (~12-20 requests), but may hit qwen's ITPM limits.
- `recursion_limit=10` caps runaway tool loops.
- `search_web` returns max 3 results; `scrape_web_page` truncates to 5,000 chars.
- Switch models in the sidebar when one hits its daily cap — quotas are per model.
