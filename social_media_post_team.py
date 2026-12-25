import ipaddress
import json
import os
import re
import socket
import time
from typing import Any
from urllib.parse import urlsplit

import pandas as pd
import requests
import streamlit as st
from bs4 import BeautifulSoup
from ddgs import DDGS
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_core.tools import tool
from langchain_groq import ChatGroq

load_dotenv()

MODEL_NAME = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
MODEL_CHOICES = [
    "openai/gpt-oss-20b",
    "qwen/qwen3.8-27b",
    "openai/gpt-oss-120b",
    "allam-2-7b",
]
MAX_PAGE_BYTES = 500_000
MAX_PROMPT_CHARS = 4000

def _truncate(text: str, limit: int = MAX_PROMPT_CHARS) -> str:
    return text[:limit] + "..." if len(text) > limit else text
PLATFORM_GUIDES = {
    "Instagram": "Use a concise, engaging caption, short paragraphs, a clear CTA, and a modest set of relevant hashtags. Avoid unsupported engagement promises.",
    "LinkedIn": "Use a professional, useful opening, readable short paragraphs, a substantive takeaway, and a clear CTA. Keep hashtags selective.",
    "Facebook": "Use a conversational, accessible tone, short paragraphs, and a clear CTA. Hashtags are optional and should be limited.",
    "X": "Keep the main post within 280 characters where practical. Put any longer context in a thread suggestion and use few or no hashtags.",
    "TikTok": "Write a short, spoken-friendly caption with an immediate hook, a simple CTA, and a few relevant hashtags.",
}


def _public_http_url(url: str) -> str:
    parsed = urlsplit(url.strip())
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise ValueError("Use a complete public http:// or https:// URL.")
    if parsed.username or parsed.password or parsed.port not in (None, 80, 443):
        raise ValueError("Credentials and nonstandard ports are not allowed.")
    host = parsed.hostname.rstrip(".")
    if host.lower() == "localhost":
        raise ValueError("Local and private network addresses cannot be scraped.")
    try:
        addresses = {ipaddress.ip_address(item[4][0].split("%")[0]) for item in socket.getaddrinfo(host, None)}
    except (OSError, ValueError) as exc:
        raise ValueError("The page host could not be resolved.") from exc
    if not addresses or any(not address.is_global for address in addresses):
        raise ValueError("Local and private network addresses cannot be scraped.")
    return parsed.geturl()


@tool
def search_web(query: str) -> str:
    """Search the public web for recent information relevant to the user's post."""
    if not query.strip():
        return "Search error: provide a non-empty search query."
    try:
        results = list(DDGS().text(query.strip(), max_results=3))
    except Exception as exc:
        return f"Search error: {exc}. Do not invent source details; rely on user-provided URLs or state that evidence is unavailable."
    if not results:
        return "No search results were found. Do not invent source details."
    return json.dumps(
        [
            {
                "title": item.get("title", ""),
                "url": item.get("href", ""),
                "snippet": item.get("body", ""),
            }
            for item in results
        ],
        ensure_ascii=True,
    )


@tool
def scrape_web_page(url: str) -> str:
    """Fetch and extract readable text from a public web page URL."""
    try:
        safe_url = _public_http_url(url)
        with requests.get(
            safe_url,
            headers={"User-Agent": "SocialPostResearchDemo/1.0"},
            timeout=(5, 12),
            allow_redirects=False,
            stream=True,
        ) as response:
            if 300 <= response.status_code < 400:
                return "Scrape error: redirects are not followed; use the destination URL directly."
            response.raise_for_status()
            content_type = response.headers.get("Content-Type", "").lower()
            if "text/html" not in content_type and "text/plain" not in content_type:
                return "Scrape error: only HTML and plain-text pages are supported."
            chunks: list[bytes] = []
            total_bytes = 0
            for chunk in response.iter_content(chunk_size=16_384):
                total_bytes += len(chunk)
                if total_bytes > MAX_PAGE_BYTES:
                    return "Scrape error: page exceeds the 500 KB text limit."
                chunks.append(chunk)
            page = b"".join(chunks).decode(response.encoding or "utf-8", errors="replace")
    except (requests.RequestException, ValueError) as exc:
        return f"Scrape error: {exc}"

    soup = BeautifulSoup(page, "html.parser")
    for element in soup(["script", "style", "noscript", "svg"]):
        element.decompose()
    title = soup.title.get_text(" ", strip=True) if soup.title else "Untitled page"
    text = re.sub(r"\s+", " ", soup.get_text(" ", strip=True))
    if not text:
        return "Scrape result: no readable page text was found."
    return f"Title: {title}\nSource: {safe_url}\nExtracted text: {text[:5_000]}"


@tool
def get_brief_fields() -> str:
    """Return the fields to capture when turning a social post request into a brief."""
    return "Capture: goal, target audience, platform, tone, key message, required details, exclusions, and call to action. Mark unspecified fields as unspecified; do not assume."


@tool
def inspect_evidence(research_notes: str) -> str:
    """Inventory source links in research notes for evidence review."""
    urls = list(dict.fromkeys(re.findall(r"https?://[^\s)\]>\"']+", research_notes)))
    if not urls:
        return "No source URLs were present in the research notes. Treat factual claims as unverified and request better sources or omit them."
    return f"Found {len(urls)} distinct source URL(s):\n" + "\n".join(urls)


@tool
def get_platform_guidelines(platform: str) -> str:
    """Return formatting guidance for a selected social platform."""
    return PLATFORM_GUIDES.get(platform, "Use a concise hook, readable formatting, a clear CTA, and only relevant hashtags. Avoid claiming platform-specific character limits.")


@tool
def measure_draft(post: str, platform: str) -> str:
    """Measure a post draft's length and count hashtags for the final review."""
    char_count = len(post)
    hashtag_count = len(re.findall(r"(?<!\w)#[\w]+", post))
    limit_note = "The X main post exceeds 280 characters." if platform == "X" and char_count > 280 else "No hard character-limit warning."
    return f"Characters: {char_count}. Hashtags: {hashtag_count}. {limit_note}"


@tool
def get_visual_guidance(platform: str) -> str:
    """Suggest accessible visual deliverable formats for a social post."""
    format_hint = {
        "Instagram": "carousel, reel, or square image",
        "LinkedIn": "single informative graphic or a short carousel",
        "Facebook": "accessible image or short video",
        "X": "single graphic or a concise video clip",
        "TikTok": "vertical short-form video",
    }.get(platform, "accessible image or short video")
    return f"Preferred format: {format_hint}. Include a visual concept and concise alt text; do not imply an image has been generated."


@tool
def get_hashtag_rules(platform: str) -> str:
    """Return hashtag count and style rules for a social platform."""
    rules = {
        "Instagram": "Use 3-5 highly relevant hashtags; mix one broad, one niche, and one branded tag if appropriate.",
        "LinkedIn": "Use 0-3 professional hashtags placed at the end; prefer none over irrelevant tags.",
        "Facebook": "Use 0-2 hashtags at most; relevance matters more than volume.",
        "X": "Use 0-2 hashtags; many strong posts use none.",
        "TikTok": "Use 3-5 trending or niche hashtags; include one broad discovery tag.",
    }
    return rules.get(platform, "Use only highly relevant hashtags; fewer is usually better.")


@tool
def get_hook_frameworks() -> str:
    """Return proven hook and CTA patterns for social posts."""
    return (
        "Hooks: question, bold claim, relatable problem, surprising stat, or 'POV' framing — match the brief's tone. "
        "CTAs: one clear action (comment, save, click, share) phrased specifically, e.g. 'Save this for later' rather than 'Engage with us'."
    )


@tool
def get_publishing_tips(platform: str) -> str:
    """Return general publishing guidance: timing, format choice, and repurposing ideas."""
    tips = {
        "Instagram": "Reels and carousels tend to reach new audiences; suggest a posting window when the target audience is most active.",
        "LinkedIn": "Weekday business hours often work for professional audiences; a single graphic or document post adds credibility.",
        "Facebook": "Community sharing and saves drive reach; pair the post with an accessible image.",
        "X": "Threads suit deeper content; post when the audience is active and reply to early engagement.",
        "TikTok": "Consistency matters; hooks in the first 1-2 seconds are critical; suggest 2-3 repurposing cuts.",
    }
    return tips.get(platform, "Suggest an optimal posting window for the target audience, a format choice, and one repurposing idea.")


@tool
def get_image_prompt_template() -> str:
    """Return a structured template for writing image-generation prompts."""
    return (
        "Image prompt template: [subject], [setting/context], [style/medium], [lighting/mood], "
        "[composition and aspect ratio for the platform], plus concise alt text describing the image for accessibility. "
        "Keep prompts specific and free of text overlays unless the user requested them."
    )


def _message_text(message: Any) -> str:
    content = getattr(message, "content", "")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(
            item.get("text", "") if isinstance(item, dict) else str(item)
            for item in content
        )
    return str(content)


def _last_agent_text(agent: Any, prompt: str) -> str:
    result = agent.invoke(
        {"messages": [{"role": "user", "content": prompt}]},
        config={"recursion_limit": 10},
    )
    return _message_text(result["messages"][-1])


def _approval_status(review: str) -> str | None:
    match = re.search(r"(?im)^\s*STATUS:\s*(APPROVED|REVISION_REQUIRED)\b", review)
    return match.group(1) if match else None


def build_team(api_key: str, workflow_state: dict[str, Any], model_name: str = MODEL_NAME) -> Any:
    llm = ChatGroq(model=model_name, temperature=0, api_key=api_key)

    planner = create_agent(
        model=llm,
        tools=[get_brief_fields],
        system_prompt="""You are the Brief and Audience Planner. Your only job is to turn the user's request into a concise, structured brief with goal, audience, platform, tone, key message, requirements, exclusions, and CTA. Use get_brief_fields. Do not research or write the post. Mark missing details unspecified.""",
    )
    researcher = create_agent(
        model=llm,
        tools=[search_web, scrape_web_page],
        system_prompt="""You are the Researcher. Your only job is to find relevant, current information using search_web and scrape_web_page. Prefer user-provided URLs, cite each fact with its source URL, distinguish direct page text from search snippets, and state when evidence is unavailable. Never invent sources or facts. Do not write the social post.""",
    )
    fact_checker = create_agent(
        model=llm,
        tools=[inspect_evidence],
        system_prompt="""You are the Fact-Check Agent. Your only job is to assess the research notes against the brief, inventory the source links with inspect_evidence, label factual claims supported, weakly supported, or unsupported, and flag conflicts or stale information. Do not add new facts or write the post. If no usable sources exist, say so plainly.""",
    )
    writer = create_agent(
        model=llm,
        tools=[],
        system_prompt="""You are the Social Post Writer. Your only job is to write one clear draft from the approved brief and fact-check notes. Follow the user's tone, audience, requirements, and CTA. Do not add unsupported factual claims. Return only the draft; do not do research or review.""",
    )
    formatter = create_agent(
        model=llm,
        tools=[get_platform_guidelines],
        system_prompt="""You are the Platform Formatter. Your only job is to adapt the supplied draft to the selected platform's layout and conventions using get_platform_guidelines. Preserve its core meaning and factual claims. Do not conduct research, add new claims, or substantially rewrite it.""",
    )
    reviewer = create_agent(
        model=llm,
        tools=[measure_draft],
        system_prompt="""You are the final Reviewer. Your only job is to compare the formatted draft against every user requirement and the brief, check factual caution and platform fit, and use measure_draft. Start your response with exactly one line: STATUS: APPROVED or STATUS: REVISION_REQUIRED. Approve only if the draft meets the request and has no unsupported factual claims. If changes are needed, list specific corrections. Do not produce a replacement post.""",
    )
    visual_concept = create_agent(
        model=llm,
        tools=[get_visual_guidance],
        system_prompt="""You are the Visual Concept Agent. Your only job is to suggest an optional image/video concept and concise alt text that match the brief. Use get_visual_guidance. Do not write or review the social post, and do not claim media was generated.""",
    )
    hashtag_strategist = create_agent(
        model=llm,
        tools=[get_hashtag_rules],
        system_prompt="""You are the Hashtag and Keyword Strategist. Your only job is to propose a small set of relevant hashtags for the approved post on the selected platform using get_hashtag_rules. Output only the hashtag block plus a one-line rationale. Do not rewrite the post or add claims.""",
    )
    hook_optimizer = create_agent(
        model=llm,
        tools=[get_hook_frameworks],
        system_prompt="""You are the Hook and CTA Optimizer. Your only job is to propose 2-3 stronger opening-hook variants and 1-2 CTA variants for the approved post using get_hook_frameworks. Output suggestions only; do not rewrite or replace the approved post.""",
    )
    publishing_advisor = create_agent(
        model=llm,
        tools=[get_publishing_tips],
        system_prompt="""You are the Publishing Advisor. Your only job is to advise on best posting time, format choice, and one repurposing idea for this post using get_publishing_tips. Output a short actionable plan. Do not rewrite the post or conduct research.""",
    )
    visual_prompt_agent = create_agent(
        model=llm,
        tools=[get_visual_guidance, get_image_prompt_template],
        system_prompt="""You are the Visual Prompt Agent. Your only job is to convert the approved post and visual concept into a ready-to-use image-generation prompt plus concise alt text using get_visual_guidance and get_image_prompt_template. Do not claim media was generated.""",
    )

    def run_pipeline(request: str, platform: str, source_urls: str = "", include_visual: bool = True, mode: str = "quick") -> str:
        stages: list[dict[str, Any]] = []
        pipeline_start = time.monotonic()

        def _stage(agent: Any, prompt: str, name: str) -> str:
            start = time.monotonic()
            prompt = _truncate(prompt)
            output = _last_agent_text(agent, prompt)
            stages.append({"name": name, "output": output, "seconds": round(time.monotonic() - start, 2)})
            return output

        if mode == "quick":
            brief = f"Platform: {platform}\nUser request:\n{_truncate(request, 1000)}"
        else:
            brief = _stage(
                planner,
                f"User request:\n{_truncate(request, 1000)}\n\nSelected platform: {platform}\nUse the selected platform unless the user explicitly requested another.",
                "Brief & Audience Planner",
            )

        if mode == "quick":
            research = fact_check = ""
            draft = _stage(
                writer,
                f"Write the post from this brief. No research is available; do not add factual claims that need sources.\n\nBrief:\n{_truncate(brief, 2000)}",
                "Writer",
            )
            formatted = draft
        else:
            research = _stage(
                researcher,
                f"Research the brief below. If source URLs are provided, scrape them first; otherwise search the public web and scrape relevant results.\n\nBrief:\n{_truncate(brief, 2000)}\n\nUser-provided source URLs:\n{source_urls or 'None'}",
                "Researcher",
            )

            fact_check = _stage(
                fact_checker,
                f"Check the research against this brief and identify exactly what is or is not supported.\n\nBrief:\n{_truncate(brief, 2000)}\n\nResearch:\n{_truncate(research, 2000)}",
                "Fact-Check Agent",
            )

            draft = _stage(
                writer,
                f"Write the post from the brief and fact-check results.\n\nBrief:\n{_truncate(brief, 2000)}\n\nFact-check:\n{_truncate(fact_check, 1500)}\n\nResearch notes:\n{_truncate(research, 1500)}",
                "Writer",
            )
            formatted = _stage(
                formatter,
                f"Format this draft for {platform}. Preserve the meaning and do not add facts.\n\nDraft:\n{draft}",
                "Platform Formatter",
            )

        review = _stage(
            reviewer,
            f"Review this final candidate against the request{' and fact-check notes' if mode != 'quick' else ''}. Use the exact status line format.\n\nUser request:\n{_truncate(request, 500)}\n\nBrief:\n{_truncate(brief, 1500)}\n\n{f'Fact-check:\n{_truncate(fact_check, 1000)}\n\n' if mode != 'quick' else ''}Platform: {platform}\n\nCandidate:\n{_truncate(formatted, 3000)}",
            "Reviewer (first pass)",
        )

        status = _approval_status(review)
        if status == "REVISION_REQUIRED":
            revised_draft = _stage(
                writer,
                f"Revise this draft using only the review corrections. Do not add unsupported claims.\n\nOriginal draft:\n{_truncate(draft, 2000)}\n\nReviewer corrections:\n{_truncate(review, 2000)}\n\nBrief:\n{_truncate(brief, 1500)}\n\nFact-check:\n{_truncate(fact_check or 'None — quick mode, no research.', 1000)}",
                "Writer (revision)",
            )
            revised = revised_draft if mode == "quick" else _stage(
                formatter,
                f"Format this revised draft for {platform}, preserving its meaning and facts.\n\nDraft:\n{revised_draft}",
                "Platform Formatter (revision)",
            )
            review = _stage(
                reviewer,
                f"Review the revised candidate against the original request{' and fact-check notes' if mode != 'quick' else ''}. Use the exact status line format.\n\nUser request:\n{_truncate(request, 500)}\n\nBrief:\n{_truncate(brief, 1500)}\n\n{f'Fact-check:\n{_truncate(fact_check, 1000)}\n\n' if mode != 'quick' else ''}Platform: {platform}\n\nCandidate:\n{_truncate(revised, 3000)}",
                "Reviewer (final pass)",
            )
            formatted = revised
            status = _approval_status(review)

        visual = ""
        if include_visual and mode != "quick":
            visual = _stage(
                visual_concept,
                f"Create an optional visual concept and alt text for a {platform} post.\n\nBrief:\n{_truncate(brief, 2000)}\n\nApproved post candidate:\n{_truncate(formatted, 2000)}",
                "Visual Concept Agent",
            )

        approved = status == "APPROVED"

        hashtags = hooks = publishing = image_prompt = ""
        if approved and mode != "quick":
            hashtags = _stage(
                hashtag_strategist,
                f"Propose hashtags for this approved {platform} post.\n\nPost:\n{_truncate(formatted, 2000)}\n\nBrief:\n{_truncate(brief, 1500)}",
                "Hashtag & Keyword Strategist",
            )
            hooks = _stage(
                hook_optimizer,
                f"Suggest hook and CTA variants for this approved {platform} post.\n\nPost:\n{_truncate(formatted, 2000)}\n\nBrief:\n{_truncate(brief, 1500)}",
                "Hook & CTA Optimizer",
            )
            publishing = _stage(
                publishing_advisor,
                f"Advise on publishing this approved {platform} post.\n\nPost:\n{_truncate(formatted, 2000)}\n\nBrief:\n{_truncate(brief, 1500)}",
                "Publishing Advisor",
            )
            if include_visual and visual:
                image_prompt = _stage(
                    visual_prompt_agent,
                    f"Turn this visual concept into an image-generation prompt for the approved {platform} post.\n\nPost:\n{_truncate(formatted, 2000)}\n\nVisual concept:\n{_truncate(visual, 1500)}",
                    "Visual Prompt Agent",
                )

        workflow_state.update(
            {
                "approved": approved,
                "post": formatted if approved else "",
                "review": review,
                "visual": visual if approved else "",
                "hashtags": hashtags,
                "hooks": hooks,
                "publishing": publishing,
                "image_prompt": image_prompt,
                "stages": stages,
                "brief": brief,
                "mode": mode,
                "platform": platform,
                "total_seconds": round(time.monotonic() - pipeline_start, 2),
            }
        )
        return "The specialist workflow is complete. " + (
            "The Reviewer approved the post." if approved else
            "The Reviewer did not approve the post; do not present a post as ready to publish."
        )

    @tool
    def run_social_media_workflow(
        request: str,
        platform: str,
        source_urls: str = "",
        include_visual: bool = True,
        mode: str = "quick",
    ) -> str:
        """Delegate a post request. mode='quick' runs planner, writer, reviewer only; mode='full' adds research, fact-check, formatting, and post-approval deliverables."""
        return run_pipeline(request, platform, source_urls, include_visual, mode)

    return create_agent(
        model=llm,
        tools=[run_social_media_workflow],
        system_prompt="""You are the Social Media Supervisor and first point of contact. Understand the user's post request, use the run_social_media_workflow tool to delegate it to the specialist team, and do not draft or invent the post yourself. Pass through the user's requirements, selected platform, source URLs, visual-concept preference, and workflow mode ('quick' or 'full'). Respect the Reviewer as the final gate.""",
    )


@st.dialog("Response evaluation")
def _evaluation_dialog(state: dict[str, Any]) -> None:
    stages = state.get("stages", [])
    total = state.get("total_seconds", 0.0)
    approved = bool(state.get("approved"))
    post = state.get("post", "")
    hashtag_count = len(re.findall(r"(?<!\w)#[\w]+", post))
    verdict = _approval_status(state.get("review", "")) or ("APPROVED" if approved else "NOT APPROVED")
    revisions = sum(1 for s in stages if "revision" in s["name"].lower())
    slowest = max(stages, key=lambda s: s.get("seconds", 0), default=None)

    cols = st.columns(4)
    cols[0].metric("Total time", f"{total:.1f}s")
    cols[1].metric("Agent calls", len(stages) + 1)
    cols[2].metric("Reviewer verdict", verdict)
    cols[3].metric("Post length", f"{len(post)} chars")

    st.markdown("**Pipeline mode:** {}  |  **Platform:** {}  |  **Revisions:** {}".format(
        state.get("mode", "?"), state.get("platform", "?"), revisions
    ))

    if stages:
        timings = pd.DataFrame(
            [{"Stage": s["name"], "Seconds": s.get("seconds", 0.0)} for s in stages]
        )
        st.markdown("**Time per agent stage**")
        st.bar_chart(timings.set_index("Stage"))
        st.dataframe(timings, hide_index=True, use_container_width=True)
        if slowest:
            st.caption(f"Slowest stage: {slowest['name']} ({slowest.get('seconds', 0):.2f}s)")

    st.markdown("**Reviewer output**")
    st.write(state.get("review", "No review recorded."))


def _show_workflow_result(state: dict[str, Any], eval_key: str = "eval") -> None:
    if not state:
        st.error("The supervisor did not start the specialist workflow. Please try again.")
        return
    if state.get("approved"):
        st.success("Reviewer approved this post.")
        st.subheader("Ready-to-use post")
        st.markdown(state["post"])
        if state.get("hashtags"):
            st.markdown("**Hashtags**")
            st.write(state["hashtags"])
        if state.get("visual"):
            with st.expander("Optional visual concept"):
                st.markdown(state["visual"])
                if state.get("image_prompt"):
                    st.markdown("**Image-generation prompt**")
                    st.code(state["image_prompt"], language=None)
        if state.get("hooks"):
            with st.expander("Hook & CTA suggestions"):
                st.markdown(state["hooks"])
        if state.get("publishing"):
            with st.expander("Publishing plan"):
                st.markdown(state["publishing"])
    else:
        st.warning("The Reviewer did not approve this draft. It is not marked ready to publish.")
        st.markdown(state.get("review", "No review status was returned."))
    with st.expander("Chain of thought — agent stages"):
        for stage in state.get("stages", []):
            seconds = stage.get("seconds")
            timing = f" · ⏱ {seconds}s" if seconds is not None else ""
            st.markdown(f"**{stage['name']}**{timing}")
            st.write(stage["output"])
    st.button("📊 Evaluate this run", key=eval_key, on_click=_evaluation_dialog, args=(state,))


def main() -> None:
    st.set_page_config(page_title="Social Media Post Team", page_icon="✍️", layout="wide")
    st.title("Social Media Post Team")
    st.caption("A supervised agent workflow: plan → research → fact-check → write → format → review.")

    with st.sidebar:
        st.header("Post settings")
        api_key = st.text_input(
            "Groq API key",
            value=os.getenv("GROQ_API_KEY", ""),
            type="password",
            help="The key is used for model requests and is not displayed.",
        )
        model_name = st.selectbox(
            "Groq model",
            MODEL_CHOICES,
            index=0,
            help="gpt-oss-20b has higher token limits for Quick mode. qwen has better tool-calling but strict ITPM limits. Each model has its own rate limit.",
        )
        platform = st.selectbox("Platform", list(PLATFORM_GUIDES))
        source_urls = st.text_area(
            "Source URLs (optional)",
            placeholder="Paste public page URLs, one per line",
        )
        mode = st.selectbox(
            "Workflow mode",
            ["Quick draft (fastest)", "Full team (research + extras)"],
            help="Quick draft: planner → writer → reviewer only (~3 requests). Full team adds researcher, fact-checker, formatter, and post-approval agents (~12-20 requests, may hit ITPM limits on qwen).",
        )
        include_visual = st.checkbox("Include an optional visual concept", value=True, disabled=mode.startswith("Quick"))
        st.caption("Use public sources you are allowed to access. Scraping is limited to public HTML/text pages.")

    if "messages" not in st.session_state:
        st.session_state.messages = []
    for index, message in enumerate(st.session_state.messages):
        with st.chat_message(message["role"]):
            if message.get("state"):
                _show_workflow_result(message["state"], eval_key=f"eval-{index}")
            else:
                st.markdown(message["content"])

    request = st.chat_input("Describe the post you want...")
    if not request:
        return
    if not api_key.strip():
        st.error("Add a Groq API key in the sidebar before starting the agents.")
        return

    urls = "\n".join(line.strip() for line in source_urls.splitlines() if line.strip())
    workflow_mode = "quick" if mode.startswith("Quick") else "full"
    prompt = (
        f"Create a social media post. Selected platform: {platform}. "
        f"Workflow mode: {workflow_mode}. "
        f"Include visual concept: {include_visual and workflow_mode == 'full'}. "
        f"User-provided source URLs:\n{urls or 'None'}\n\n"
        f"User request:\n{request}"
    )
    with st.chat_message("user"):
        st.markdown(request)
    with st.chat_message("assistant"):
        with st.status("Agent workflow running...", expanded=True) as status:
            state: dict[str, Any] = {}
            t0 = time.monotonic()
            try:
                supervisor = build_team(api_key.strip(), state, model_name)
                status.update(label="Supervisor delegating to specialist team...", state="running")
                supervisor.invoke({"messages": [{"role": "user", "content": prompt}]})
            except Exception as exc:
                message = str(exc)
                if "429" in message or "rate_limit" in message.lower() or "RateLimit" in type(exc).__name__:
                    st.error(f"Groq rate limit reached for this model: {message[:300]} Try a different model in the sidebar or wait and retry.")
                elif "413" in message or "Request too large" in message or "tokens" in message.lower():
                    st.error(f"Prompt too large for this model's token limit: {message[:400]}. Try Quick draft mode or switch to a model with higher limits.")
                elif "Failed to parse tool call" in message or "tool_use_failed" in message:
                    st.error(f"Tool-calling format error with this model: {message[:400]}. Try switching to 'qwen/qwen3.8-27b' or 'openai/gpt-oss-120b' in the sidebar.")
                else:
                    st.error(f"The workflow could not complete: {exc}")
                return
            if "stages" in state:
                state["stages"].insert(0, {"name": "Supervisor", "output": f"Delegated to {state.get('mode', 'quick')} workflow.", "seconds": round(time.monotonic() - t0, 2)})
            else:
                state["stages"] = [{"name": "Supervisor", "output": "No stages recorded.", "seconds": round(time.monotonic() - t0, 2)}]
            status.update(label=f"Workflow complete in {state.get('total_seconds', 0):.1f}s", state="complete", expanded=False)
        _show_workflow_result(state)

    st.session_state.messages.extend(
        [
            {"role": "user", "content": request},
            {"role": "assistant", "state": state, "content": ""},
        ]
    )


if __name__ == "__main__":
    main()
