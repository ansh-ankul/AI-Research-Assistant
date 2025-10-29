"""
LangGraph workflow for the Multi-Agent Research Assistant.
Defines the state graph and agent collaboration flow.
"""
import pandas as pd
from typing import Dict, Any, List, Optional, TypedDict
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolExecutor
from src.agents import PlannerAgent, ResearcherAgent, SummarizerAgent
from src.memory import shared_memory


class ResearchState(TypedDict):
    """State definition for the research workflow."""
    # Input
    topic: str
    mode: str  # "academic" or "general"
    
    # Agent outputs
    planner_output: Optional[Dict[str, Any]]
    researcher_output: Optional[Dict[str, Any]]
    summarizer_output: Optional[Dict[str, Any]]
    
    # Workflow state
    current_agent: str
    status: str  # "running", "completed", "error"
    error_message: Optional[str]
    
    # Results
    final_summary: Optional[Dict[str, Any]]
    execution_log: List[Dict[str, Any]]


class ResearchWorkflow:
    """
    LangGraph-based workflow for multi-agent research collaboration.
    """
    
    def __init__(self):
        """Initialize the research workflow."""
        self.planner = PlannerAgent()
        self.researcher = ResearcherAgent()
        self.summarizer = SummarizerAgent()
        
        # Create the state graph
        self.graph = self._create_graph()
    
    def _create_graph(self) -> StateGraph:
        """Create the LangGraph state graph."""
        workflow = StateGraph(ResearchState)
        
        # Add nodes for each agent
        workflow.add_node("planner", self._planner_node)
        workflow.add_node("researcher", self._researcher_node)
        workflow.add_node("summarizer", self._summarizer_node)
        
        # Define the flow
        workflow.set_entry_point("planner")
        
        # Add edges
        workflow.add_edge("planner", "researcher")
        workflow.add_edge("researcher", "summarizer")
        workflow.add_edge("summarizer", END)
        
        return workflow.compile()
    
    def _planner_node(self, state: ResearchState) -> ResearchState:
        """Execute the Planner agent."""
        try:
            # Create execution plan
            plan_result = self.planner.create_plan(
                user_input=state["topic"],
                mode=state["mode"]
            )
            
            # Update state
            state["planner_output"] = plan_result
            state["current_agent"] = "planner"
            state["status"] = plan_result.get("status", "completed")
            
            # Add to execution log
            if "execution_log" not in state:
                state["execution_log"] = []
            
            state["execution_log"].append({
                "agent": "planner",
                "status": plan_result.get("status", "completed"),
                "reasoning": plan_result.get("reasoning", ""),
                "timestamp": str(pd.Timestamp.now())
            })
            
            if plan_result.get("status") == "error":
                state["error_message"] = plan_result.get("error", "Unknown error in planner")
                state["status"] = "error"
            
        except Exception as e:
            state["status"] = "error"
            state["error_message"] = f"Planner error: {str(e)}"
            state["planner_output"] = {"status": "error", "error": str(e)}
        
        return state
    
    def _researcher_node(self, state: ResearchState) -> ResearchState:
        """Execute the Researcher agent."""
        try:
            # Get plan from planner
            plan = state.get("planner_output", {}).get("plan", {})
            
            # Research the topic
            research_result = await self.researcher.research_topic(
                topic=state["topic"],
                mode=state["mode"],
                plan=plan
            )
            
            # Update state
            state["researcher_output"] = research_result
            state["current_agent"] = "researcher"
            state["status"] = research_result.get("status", "completed")
            
            # Add to execution log
            state["execution_log"].append({
                "agent": "researcher",
                "status": research_result.get("status", "completed"),
                "reasoning": research_result.get("reasoning", ""),
                "findings_count": len(research_result.get("findings", [])),
                "timestamp": str(pd.Timestamp.now())
            })
            
            if research_result.get("status") == "error":
                state["error_message"] = research_result.get("error", "Unknown error in researcher")
                state["status"] = "error"
            
        except Exception as e:
            state["status"] = "error"
            state["error_message"] = f"Researcher error: {str(e)}"
            state["researcher_output"] = {"status": "error", "error": str(e)}
        
        return state
    
    def _summarizer_node(self, state: ResearchState) -> ResearchState:
        """Execute the Summarizer agent."""
        try:
            # Summarize the research
            summary_result = await self.summarizer.summarize_research(
                topic=state["topic"],
                mode=state["mode"]
            )
            
            # Update state
            state["summarizer_output"] = summary_result
            state["current_agent"] = "summarizer"
            state["status"] = summary_result.get("status", "completed")
            state["final_summary"] = summary_result.get("summary")
            
            # Add to execution log
            state["execution_log"].append({
                "agent": "summarizer",
                "status": summary_result.get("status", "completed"),
                "reasoning": summary_result.get("reasoning", ""),
                "summary_created": summary_result.get("summary") is not None,
                "timestamp": str(pd.Timestamp.now())
            })
            
            if summary_result.get("status") == "error":
                state["error_message"] = summary_result.get("error", "Unknown error in summarizer")
                state["status"] = "error"
            else:
                state["status"] = "completed"
            
        except Exception as e:
            state["status"] = "error"
            state["error_message"] = f"Summarizer error: {str(e)}"
            state["summarizer_output"] = {"status": "error", "error": str(e)}
        
        return state
    
    async def run_research(self, topic: str, mode: str = "general") -> Dict[str, Any]:
        """
        Run the complete research workflow.
        
        Args:
            topic: Research topic
            mode: "academic" or "general"
            
        Returns:
            Complete research results
        """
        # Initialize state
        initial_state: ResearchState = {
            "topic": topic,
            "mode": mode,
            "planner_output": None,
            "researcher_output": None,
            "summarizer_output": None,
            "current_agent": "planner",
            "status": "running",
            "error_message": None,
            "final_summary": None,
            "execution_log": []
        }
        
        try:
            # Run the graph
            final_state = await self.graph.ainvoke(initial_state)
            
            # Prepare results
            results = {
                "topic": final_state["topic"],
                "mode": final_state["mode"],
                "status": final_state["status"],
                "execution_log": final_state["execution_log"],
                "planner_output": final_state["planner_output"],
                "researcher_output": final_state["researcher_output"],
                "summarizer_output": final_state["summarizer_output"],
                "final_summary": final_state["final_summary"]
            }
            
            if final_state["status"] == "error":
                results["error_message"] = final_state["error_message"]
            
            return results
            
        except Exception as e:
            return {
                "topic": topic,
                "mode": mode,
                "status": "error",
                "error_message": f"Workflow error: {str(e)}",
                "execution_log": [],
                "planner_output": None,
                "researcher_output": None,
                "summarizer_output": None,
                "final_summary": None
            }
    
    def get_graph_visualization(self) -> str:
        """
        Get a visualization of the workflow graph.
        
        Returns:
            Mermaid diagram string
        """
        return """
        graph TD
            A[User Input] --> B[Planner Agent]
            B --> C[Researcher Agent]
            C --> D[Summarizer Agent]
            D --> E[Final Summary]
            
            B --> F[Shared Memory]
            C --> F
            D --> F
            
            F --> G[FAISS Vector Store]
            
            style A fill:#e1f5fe
            style B fill:#f3e5f5
            style C fill:#e8f5e8
            style D fill:#fff3e0
            style E fill:#fce4ec
            style F fill:#f1f8e9
            style G fill:#e0f2f1
        """
    
    def get_execution_stats(self, results: Dict[str, Any]) -> Dict[str, Any]:
        """
        Get execution statistics from results.
        
        Args:
            results: Research results
            
        Returns:
            Execution statistics
        """
        execution_log = results.get("execution_log", [])
        
        stats = {
            "total_agents_executed": len(execution_log),
            "successful_agents": len([log for log in execution_log if log.get("status") == "completed"]),
            "failed_agents": len([log for log in execution_log if log.get("status") == "error"]),
            "execution_time": "N/A",  # Could be calculated if timestamps are tracked
            "memory_stats": shared_memory.get_stats()
        }
        
        # Add agent-specific stats
        if results.get("researcher_output"):
            findings = results["researcher_output"].get("findings", [])
            stats["sources_found"] = len(findings)
            stats["avg_relevance_score"] = sum(
                f.get("relevance_score", 0) for f in findings
            ) / len(findings) if findings else 0
        
        return stats


# Global workflow instance
research_workflow = ResearchWorkflow()
