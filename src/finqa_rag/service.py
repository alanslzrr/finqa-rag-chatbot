"""Wires configuration, index, model and tools together for the CLI and the interface."""

from finqa_rag.config import Settings
from finqa_rag.generation.assistant import Assistant
from finqa_rag.generation.ollama import OllamaClient
from finqa_rag.retrieval.embedder import SentenceTransformerEmbedder
from finqa_rag.retrieval.index import load_index
from finqa_rag.retrieval.retriever import PageRetriever
from finqa_rag.tools.base import ToolRegistry
from finqa_rag.tools.calculator import CalculatorTool
from finqa_rag.tools.quotes import StockQuoteTool


def build_retriever(settings: Settings) -> PageRetriever:
    index = load_index(settings.index_dir, settings.embedding_model)
    embedder = SentenceTransformerEmbedder(settings.embedding_model)
    return PageRetriever(index.pages, index.units, index.vectors, embedder)


def build_client(settings: Settings) -> OllamaClient:
    return OllamaClient(
        settings.ollama_url,
        settings.ollama_model,
        connect_timeout=settings.ollama_connect_timeout,
        read_timeout=settings.ollama_read_timeout,
        context_tokens=settings.ollama_context_tokens,
        max_output_tokens=settings.max_output_tokens,
    )


def build_quote_tool(settings: Settings) -> StockQuoteTool:
    key = settings.finnhub_api_key
    return StockQuoteTool(key.get_secret_value() if key else None, timeout=settings.finnhub_timeout)


def build_assistant(settings: Settings, client: OllamaClient) -> Assistant:
    return Assistant(client, ToolRegistry([CalculatorTool(), build_quote_tool(settings)]))
