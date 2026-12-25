# WORKFLOW_BLUEPRINT — Social Media Post Team

**Module:** 13 Multi-Agent Systems  
**Framework:** LangChain + LangGraph  
**UI:** Streamlit  
**Pattern:** Supervisor with specialist subagents (agents-as-tools)

| Agent | One clear job | Tool / responsibility |
|---|---|---|
| Supervisor Agent | Understand the request and start the specialist workflow | `run_social_media_workflow()` |
| Brief & Audience Planner | Convert the request into a structured brief | `get_brief_fields()` |
| Researcher | Find and extract relevant public-web information | `search_web()`, `scrape_web_page()` |
| Fact-Check Agent | Assess whether researched claims have supporting sources | `inspect_evidence()` |
| Writer | Draft a post from the brief and supported facts | Drafts only; no research or review |
| Platform Formatter | Adapt the draft to the selected platform's conventions | `get_platform_guidelines()` |
| Reviewer | Check requirements, support, and platform fit; approve or request revision | `measure_draft()` |
| Hashtag & Keyword Strategist | Propose a platform-appropriate hashtag set for the approved post | `get_hashtag_rules()` |
| Hook & CTA Optimizer | Suggest stronger hook and CTA variants (suggestions only) | `get_hook_frameworks()` |
| Publishing Advisor | Recommend timing, format, and repurposing for the approved post | `get_publishing_tips()` |
| Visual Concept Agent | Suggest optional media concept and alt text | `get_visual_guidance()` |
| Visual Prompt Agent | Turn the visual concept into an image-generation prompt + alt text | `get_visual_guidance()`, `get_image_prompt_template()` |

## Workflow

Supervisor → Brief Planner → Researcher → Fact-Checker → Writer → Platform Formatter → Reviewer → END  
After approval only: Hashtag Strategist → Hook & CTA Optimizer → Publishing Advisor → Visual Prompt Agent (if visual enabled). The post-approval agents produce companion deliverables; they never modify the approved post.

## Safety
- The Researcher cites URLs and distinguishes scraped page text from search snippets.
- Scraping is restricted to public HTTP(S) HTML/text pages; redirects and local/private addresses are blocked.
- Unsupported factual claims must be omitted or flagged.
- The Reviewer must explicitly approve before the UI labels a post ready to publish; one revision is allowed.
- Post-approval agents (hashtags, hooks, publishing plan, visual prompt) run only on approved posts and never alter the approved text.
- Human review is recommended before publication.
