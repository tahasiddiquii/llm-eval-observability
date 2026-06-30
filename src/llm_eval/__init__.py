"""llm-eval-observability — evaluate and observe LLM/RAG systems.

Public surface: build a RAG system under test, run it through the evaluation
harness, get RAGAS-style + LLM-as-a-judge metrics, Langfuse traces, and a
CI-gateable report.
"""

from llm_eval.config import Settings, get_settings
from llm_eval.harness import EvalHarness

__version__ = "0.1.0"

__all__ = ["EvalHarness", "Settings", "get_settings", "__version__"]
