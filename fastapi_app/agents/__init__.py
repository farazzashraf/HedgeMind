import os
import re
import time
import logging
from langchain_openai import ChatOpenAI
from langgraph.graph import END, StateGraph

from .state import CandidateAssessmentState, ProjectAnalysisState
from .architect import architect_node
from .investigator import investigator_node
from .reporter import reporter_node
from .biographer import biographer_node
from .encoder import encoder_node
from .persistence import persistence_node

logger = logging.getLogger(__name__)

__all__ = [
    "ProjectAnalysisState",
    "CandidateAssessmentState",
    "LangGraphAgents",
    "create_assessment_workflow"
]

class LangGraphAgents:
    """LangGraph-based multi-agent orchestration system."""

    def __init__(self) -> None:
        self.openrouter_key = os.getenv("OPENROUTER_API_KEY")
        self.groq_key = os.getenv("GROQ_API_KEY")

        self.ollama_url = os.getenv("OLLAMA_URL", "http://localhost:11434/v1")

        # Determine initial provider based on available keys
        self.provider_order = ["openrouter", "groq", "ollama"]
        self.provider = "ollama" # Default fallback
        
        # if self.groq_key:
        #     self.provider = "groq"

        self.provider_index = self.provider_order.index(self.provider) if self.provider in self.provider_order else 2
        logger.info(f"🚀 Initial LLM provider: {self.provider}")
        
        self._init_llm_clients()

    def _init_llm_clients(self):
        # Default initialization (matches original setup)
        self.model = "gpt-oss"
        self.reasoning_model = "deepseek-r1"
        self.supported_model = "gpt-oss"
        self.fallback_model = "MFDoom/deepseek-r1-tool-calling"
        base_url = self.ollama_url
        api_key = "ollama"

        if self.provider == "groq":
            self.model = "meta-llama/llama-4-scout-17b-16e-instruct"
            self.reasoning_model = "qwen/qwen3-32b"
            self.supported_model = "qwen/qwen3-32b"
            self.fallback_model = "meta-llama/llama-4-scout-17b-16e-instruct"
            base_url = "https://api.groq.com/openai/v1"
            api_key = self.groq_key

        self.llm_primary = ChatOpenAI(model=self.model, api_key=api_key, base_url=base_url, temperature=0.1, max_tokens=4096, streaming=False, model_kwargs={"stream": False})
        self.llm_reasoning = ChatOpenAI(model=self.reasoning_model, api_key=api_key, base_url=base_url, temperature=0.2, max_tokens=4096, streaming=False, model_kwargs={"stream": False})
        self.llm_supported = ChatOpenAI(model=self.supported_model, api_key=api_key, base_url=base_url, temperature=0.1, max_tokens=4096, streaming=False, model_kwargs={"stream": False})
        self.llm_fallback = ChatOpenAI(model=self.fallback_model, api_key=api_key, base_url=base_url, temperature=0.1, max_tokens=4096, streaming=False, model_kwargs={"stream": False})

    def _invoke_llm(self, agent_type: str, messages, config: dict = None, tools: list = None, retries: int = 0):
        def call_once():
            attr = {
                "primary": "llm_primary",
                "reasoning": "llm_reasoning",
                "supported": "llm_supported",
                "fallback": "llm_fallback",
            }.get(agent_type, "llm_primary")
            llm = getattr(self, attr)
            if config: llm = llm.with_config(config)
            if tools: llm = llm.bind_tools(tools)
            return llm.invoke(messages, stream=False)

        try:
            response = call_once()
            if hasattr(response, 'content') and isinstance(response.content, str):
                # Clean <think> tags from DeepSeek R1 models
                content = re.sub(r'(?i)<think>.*?</think>', '', response.content, flags=re.DOTALL)
                content = re.sub(r'(?i).*?</think>', '', content, flags=re.DOTALL)
                response.content = content.strip()
            return response 
        except Exception as e:
            error_str = str(e).lower()
            # CHECK 2: Retryable Errors (Rate Limit, Server Error)
            is_retryable = ("rate_limit" in error_str or "429" in error_str or "500" in error_str or "503" in error_str)
            if is_retryable and retries < 3:
                wait_time = 2 ** retries
                logger.warning(f"⏳ API busy (429/500). Retrying in {wait_time} seconds... (Attempt {retries + 1}/3)")
                time.sleep(wait_time)
                return self._invoke_llm(agent_type, messages, config, tools, retries=retries + 1)
            else:
                if is_retryable:
                    logger.error("❌ Max retries reached. Giving up.")
                raise e

    def _get_llm(self, agent_type: str = "primary", temperature: float = None):
        class LLMProxy:
            def __init__(self, parent, type_):
                self.parent = parent
                self.type = type_
                self._config = {}
                self._tools = []
            def with_config(self, cfg): self._config = cfg; return self
            def bind_tools(self, tools): self._tools = tools; return self
            def invoke(self, msgs): return self.parent._invoke_llm(self.type, msgs, config=self._config, tools=self._tools)
        
        proxy = LLMProxy(self, agent_type)
        if temperature: proxy.with_config({"temperature": temperature})
        return proxy

    # Attach nodes to class
    architect_node = architect_node
    investigator_node = investigator_node
    reporter_node = reporter_node
    biographer_node = biographer_node
    encoder_node = encoder_node
    persistence_node = persistence_node


def create_assessment_workflow():
    """Create the LangGraph workflow with the investigator agent."""
    agents = LangGraphAgents()
    workflow = StateGraph(CandidateAssessmentState)
    
    workflow.add_node("architect", agents.architect_node)
    workflow.add_node("investigator", agents.investigator_node)
    workflow.add_node("reporter", agents.reporter_node)
    workflow.add_node("biographer", agents.biographer_node)
    workflow.add_node("encoder", agents.encoder_node)
    workflow.add_node("persistence", agents.persistence_node)

    workflow.add_edge("architect", "investigator")
    workflow.add_edge("investigator", "reporter")
    workflow.add_edge("reporter", "biographer")
    workflow.add_edge("biographer", "encoder")
    workflow.add_edge("encoder", "persistence")
    workflow.add_edge("persistence", END)
    
    workflow.set_entry_point("architect")
    return workflow.compile()
