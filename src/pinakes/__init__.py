"""Pinakes local knowledge retrieval and grounded-answer pipeline."""

from pinakes.answering import AnswerGenerator
from pinakes.application import PinakesApplication
from pinakes.config import ApplicationConfig
from pinakes.context import ContextBuilder
from pinakes.graph import GraphIndex, KnowledgeGraphBuilder
from pinakes.graph_retrieval import GraphAugmentedRetriever
from pinakes.llm import OllamaChatModel
from pinakes.prompting import GroundedPromptBuilder
from pinakes.role_scope import RoleScopeAwareRetriever

__all__ = [
    "AnswerGenerator",
    "ApplicationConfig",
    "ContextBuilder",
    "GroundedPromptBuilder",
    "GraphAugmentedRetriever",
    "GraphIndex",
    "KnowledgeGraphBuilder",
    "OllamaChatModel",
    "PinakesApplication",
    "RoleScopeAwareRetriever",
    "__version__",
]

__version__ = "0.1.0"
