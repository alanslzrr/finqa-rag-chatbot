"""Chat interface. Start it with ``finqa-rag ui``."""

import asyncio
import logging
from functools import lru_cache

import chainlit as cl
from chainlit.input_widget import InputWidget, Select

from finqa_rag.config import get_settings
from finqa_rag.generation.assistant import Completed, TextDelta, ToolUsed
from finqa_rag.generation.context import format_context, format_page_body
from finqa_rag.generation.grounding import check_tools
from finqa_rag.generation.ollama import ModelError
from finqa_rag.retrieval.retriever import Hit, PageRetriever, Scope
from finqa_rag.service import build_assistant, build_client, build_retriever
from finqa_rag.tools.quotes import StockQuoteTool

logger = logging.getLogger(__name__)

ALL = "All"
PANEL_DELAY_SECONDS = 0.5
EXAMPLES = (
    (
        "Union Pacific: accrued wages",
        "What was the percentage change in Union Pacific's accrued wages and vacation from 2007 "
        "to 2008?",
    ),
    (
        "Intel: owned facilities",
        "What percentage of Intel's major facilities by square footage were owned as of "
        "December 28, 2013?",
    ),
    ("Live quote", "What is the current price of AAPL?"),
)


@lru_cache(maxsize=1)
def retriever() -> PageRetriever:
    return build_retriever(get_settings())


@cl.on_app_startup
def load_index() -> None:
    """Load index and embedding model before the first visit instead of during it."""
    try:
        retriever()
    except FileNotFoundError as error:
        # The chat shows the same message; the server stays up so that it can be read.
        logger.warning("%s", error)


@cl.set_starters  # type: ignore[arg-type]
async def starters() -> list[cl.Starter]:
    return [cl.Starter(label=label, message=message) for label, message in EXAMPLES]


@cl.on_chat_start
async def start() -> None:
    settings = get_settings()
    try:
        search = await asyncio.to_thread(retriever)
        async with build_client(settings) as client:
            installed = await client.installed_models()
    except (FileNotFoundError, ModelError) as error:
        await cl.ErrorMessage(content=str(error)).send()
        return
    if settings.ollama_model not in installed:
        await cl.ErrorMessage(
            content=f"Model {settings.ollama_model} is not installed. "
            f"Run `ollama pull {settings.ollama_model}`."
        ).send()

    tickers = sorted({page.ticker for page in search.pages})
    years = sorted({page.year for page in search.pages}, reverse=True)
    widgets: list[InputWidget] = [
        Select(
            id="company",
            label="Company",
            description="Ticker of the company whose filings are searched",
            values=[ALL, *tickers],
            initial_index=0,
        ),
        Select(
            id="year",
            label="Annual report",
            description="Year of the filing",
            values=[ALL, *map(str, years)],
            initial_index=0,
        ),
    ]
    await cl.ChatSettings(widgets).send()


def current_scope() -> Scope:
    chosen = cl.user_session.get("chat_settings") or {}
    company, year = chosen.get("company", ALL), chosen.get("year", ALL)
    return Scope(None if company == ALL else company, None if year == ALL else int(year))


async def search(question: str) -> list[Hit]:
    scope = current_scope()
    limits = " ".join(str(value) for value in (scope.ticker, scope.year) if value is not None)
    # The avatar route accepts letters, digits, spaces, dots, hyphens and underscores only.
    name = f"filing search - {limits}" if limits else "filing search"
    async with cl.Step(name=name, type="retrieval", show_input=False) as step:
        found = await asyncio.to_thread(
            retriever().search, question, get_settings().retrieved_pages, scope
        )
        lines = [
            f"{number}. {hit.page.title} (best match: {hit.unit.kind})"
            for number, hit in enumerate(found, start=1)
        ]
        step.output = "\n".join(lines) or "No page matches this company and year."
    return found


async def show_tool(used: ToolUsed) -> None:
    name = "live quote" if used.call.name == StockQuoteTool.name else "calculator"
    async with cl.Step(name=name, type="tool", show_input=False) as step:
        step.output = used.result.content
        step.is_error = not used.result.ok


async def send_sources(hits: list[Hit], message_id: str) -> None:
    """Attach the pages to the answer and open the best one in the side panel.

    When pages arrive, Chainlit fills the panel with every page of the chat under the title of the
    last one. The panel is therefore set again after the browser has handled them. It receives a
    copy, because sending an attached page a second time would restore the full stack.
    """
    for hit in hits:
        page = cl.Text(name=hit.page.title, content=format_page_body(hit.page), display="side")
        await page.send(for_id=message_id)
    await asyncio.sleep(PANEL_DELAY_SECONDS)
    best = hits[0].page
    copy = cl.Text(name=best.title, content=format_page_body(best), display="page")
    await cl.ElementSidebar.set_elements([copy], key=message_id)
    await cl.ElementSidebar.set_title(best.title)


@cl.on_message
async def answer(message: cl.Message) -> None:
    # An empty list closes the panel. Without this, a page of the previous question would stay
    # open beside an answer that has another source or none.
    await cl.ElementSidebar.set_elements([])
    try:
        hits = await search(message.content)
    except FileNotFoundError as error:
        await cl.ErrorMessage(content=str(error)).send()
        return
    pages = [hit.page for hit in hits]
    reply = cl.Message(content="")
    settings = get_settings()
    try:
        async with build_client(settings) as client:
            async for event in build_assistant(settings, client).stream(message.content, pages):
                match event:
                    case TextDelta(text=text):
                        # The model separates text around a tool call with blank lines.
                        await reply.stream_token(text if reply.content else text.lstrip())
                    case ToolUsed():
                        if reply.content:
                            # The model repeats its draft after the call, below the tool step.
                            await reply.remove()
                            reply = cl.Message(content="")
                        await show_tool(event)
                    case Completed():
                        completed = event
    except ModelError as error:
        await cl.ErrorMessage(content=str(error)).send()
        return

    if not reply.content:
        await reply.stream_token(completed.text.strip())
    missing = check_tools(completed.tools, format_context(pages))
    if missing:
        listed = ", ".join(f"{value:,.10g}" for value in missing)
        await reply.stream_token(f"\n\nFigures used but not printed in the sources: {listed}.")
    if any(used.call.name == StockQuoteTool.name for used in completed.tools):
        # A market quote does not come from a filing.
        await reply.send()
        return
    if hits:
        listed = "\n".join(f"{n}. {hit.page.title}" for n, hit in enumerate(hits, start=1))
        await reply.stream_token(f"\n\n**Sources**\n\n{listed}")
    await reply.send()
    if hits:
        await send_sources(hits, reply.id)
