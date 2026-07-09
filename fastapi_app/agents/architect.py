import time
import logging
from langchain_core.messages import SystemMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool
from .state import ProjectAnalysisState
from .utils import qdrant_retrieve

logger = logging.getLogger(__name__)

def architect_node(self, state: ProjectAnalysisState) -> ProjectAnalysisState:
    start_time = time.time()
    logger.info(f"🏗️ Agent 1: Agentic Architect - Processing {state.repo_url}")
    
    # 1. Define the Architect's specific search tool
    @tool
    def explore_architecture(query: str) -> str:
        """Search the codebase specifically for architectural configuration, dependencies, and structural patterns.
        
        Args:
            query: e.g., "package.json", "docker-compose", "database schema", "API routes"
        """
        cid = state.metadata.get('candidate_id')
        pid = state.project_id
        
        logger.info(f"    📐 Architect Searching: '{query}'")
        
        results = qdrant_retrieve(
            query=query, 
            project_id=pid, 
            candidate_id=cid,
            top_k=3,            
            score_threshold=0.1,
            # task_type="RETRIEVAL_QUERY"
            task_type="search_query"
        )
        
        if results:
            formatted = []
            for r in results:
                path = r.get('file_path', 'unknown')
                code_snippet = r.get('text', '')[:1000] # Limit chunk size
                formatted.append(f"File: {path}\nContent:\n{code_snippet}")
            return "\n---\n".join(formatted)
        else:
            return "No matching architecture or dependency files found for this query."

    # Bind the tool to the supported/tool-calling LLM
    llm_with_tools = self._get_llm("supported").bind_tools([explore_architecture])

    try:
        file_tree = "\n".join([d.meta_data.get('file_path', '') for d in state.docs])
        readme = next((d.text for d in state.docs if 'README' in d.meta_data.get('file_path', '').upper()), "No README found")
        
        system_prompt = """You are a Lead Systems Architect. 
        Your goal is to build a verifiable "Architectural Blueprint" of this candidate's project.
        
        PROTOCOL:
        1. You have the File Tree and README to start.
        2. You MUST use the `explore_architecture` tool to look at foundational files to verify the stack.
        3. Do a maximum of 3-5 searches to understand the foundation.
        4. Once you understand the system, stop searching and output the blueprint.

        OUTPUT FORMAT (When you are done searching):
        PROJECT SUMMARY:
        [1-2 sentences on what this app does]

        TECHNICAL PROFILE:
        - Core Technologies: [e.g., React, Python, PostgreSQL]
        - Architecture Pattern: [e.g., Next.js App Router, FastAPI Microservice]
        - Infrastructure: [e.g., Dockerized, Local only]

        TESTABLE CLAIMS:
        [List 5-8 specific, verifiable claims for the Investigator to check]
        1. "Uses Next.js App router with server components"
        2. "Implements JWT Authentication in middleware"
        3. "Connects to PostgreSQL using Prisma ORM"
        """
        
        history = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=f"FILE TREE:\n{file_tree}\n\nREADME:\n{readme}\n\nBegin your architectural discovery.")
        ]
        
        search_count = 0
        MAX_SEARCHES = 5
        MAX_TURNS = 15
        
        # The Agentic Loop
        for turn in range(MAX_TURNS):
            if len(history) > 20:
                logger.warning("⚠️ Architect context limit reached.")
                break
                
            try:
                ai_msg = llm_with_tools.invoke(history)
            except Exception as e:
                logger.error(f"❌ Architect LLM invocation failed: {e}")
                state.blueprint = f"Architect analysis failed: {e}"
                break
                
            history.append(ai_msg)
            
            # If the agent didn't call a tool, it means it generated the final blueprint!
            if not ai_msg.tool_calls:
                state.blueprint = ai_msg.content.strip() if ai_msg.content else ""
                break
                
            # Execute tool calls
            for tool_call in ai_msg.tool_calls:
                if tool_call.get("name") == "explore_architecture":
                    search_count += 1
                    
                    if search_count > MAX_SEARCHES:
                        logger.info("    ⚠️ Architect reached max searches. Forcing blueprint generation.")
                        history.append(HumanMessage(content="SYSTEM: Search budget exhausted. Output your final Architectural Blueprint now."))
                        final_response = llm_with_tools.invoke(history)
                        state.blueprint = final_response.content if final_response.content else "Incomplete blueprint generated."
                        return state
                        
                    try:
                        result = explore_architecture.invoke(tool_call)
                        history.append(ToolMessage(content=result, tool_call_id=tool_call.get("id")))
                    except Exception as e:
                        history.append(ToolMessage(content=f"Error: {e}", tool_call_id=tool_call.get("id")))

        if not state.blueprint:
            state.blueprint = "Architectural analysis incomplete."

        logger.info(f"✅ Blueprint generated in {time.time() - start_time:.2f}s using {search_count} searches.")
        return state
        
    except Exception as e:
        logger.error(f"❌ Architect node failed: {e}")
        raise
