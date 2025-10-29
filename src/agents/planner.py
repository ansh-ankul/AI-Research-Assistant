"""
Planner Agent - Analyzes user input and creates execution plans.
"""
from typing import Dict, Any, List
from langchain_openai import ChatOpenAI
from langchain.schema import HumanMessage, SystemMessage
from src.config import settings


class PlannerAgent:
    """
    Planner Agent that analyzes user input and creates execution plans.
    Decides which agents to invoke and in what order.
    """
    
    def __init__(self):
        """Initialize the Planner Agent."""
        self.llm = ChatOpenAI(
            model=settings.OPENAI_MODEL,
            temperature=settings.TEMPERATURE,
            max_tokens=settings.MAX_TOKENS,
            openai_api_key=settings.OPENAI_API_KEY
        )
    
    def create_plan(self, user_input: str, mode: str = "general") -> Dict[str, Any]:
        """
        Create an execution plan based on user input.
        
        Args:
            user_input: The research topic or paper URL
            mode: "academic" for research papers, "general" for articles
            
        Returns:
            Dictionary containing the execution plan and reasoning
        """
        system_prompt = f"""You are a Planner Agent for a Multi-Agent Research Assistant. 
        Your role is to analyze user input and create a detailed execution plan.

        Available agents:
        1. Researcher Agent - Searches for relevant sources and extracts information
        2. Summarizer Agent - Synthesizes findings into a structured summary

        Current mode: {mode}
        - If mode is "academic": Focus on academic papers, research databases, arXiv, etc.
        - If mode is "general": Focus on general articles, news, blogs, etc.

        Create a plan that:
        1. Analyzes the user input to understand what they want to research
        2. Determines the appropriate search strategy
        3. Defines what information the Researcher should gather
        4. Specifies how the Summarizer should structure the final output
        5. Provides clear reasoning for each step

        Return your response as a JSON object with this structure:
        {{
            "analysis": "Your analysis of the user input",
            "reasoning": "Your reasoning for the plan",
            "plan": {{
                "researcher_tasks": ["task1", "task2", "task3"],
                "search_strategy": "description of search approach",
                "expected_sources": "types of sources to find",
                "summarizer_instructions": "how to structure the final summary"
            }},
            "next_agent": "researcher"
        }}"""

        human_prompt = f"""User Input: {user_input}
        Mode: {mode}

        Please create a detailed execution plan for researching this topic."""

        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=human_prompt)
        ]

        try:
            response = self.llm.invoke(messages)
            plan_text = response.content
            
            # Try to extract JSON from the response
            import json
            import re
            
            # Look for JSON in the response
            json_match = re.search(r'\{.*\}', plan_text, re.DOTALL)
            if json_match:
                plan_data = json.loads(json_match.group())
            else:
                # Fallback if JSON parsing fails
                plan_data = {
                    "analysis": f"User wants to research: {user_input}",
                    "reasoning": "Created a standard research plan",
                    "plan": {
                        "researcher_tasks": [
                            f"Search for information about {user_input}",
                            "Find 3-5 relevant sources",
                            "Extract key information from each source"
                        ],
                        "search_strategy": f"Search for {user_input} using web search",
                        "expected_sources": "Academic papers and articles" if mode == "academic" else "Articles and web content",
                        "summarizer_instructions": "Create a 3-point executive summary with key citations"
                    },
                    "next_agent": "researcher"
                }
            
            return {
                "agent": "planner",
                "status": "completed",
                "plan": plan_data,
                "reasoning": plan_data.get("reasoning", "Standard research plan created"),
                "next_agent": plan_data.get("next_agent", "researcher")
            }
            
        except Exception as e:
            return {
                "agent": "planner",
                "status": "error",
                "error": str(e),
                "plan": {
                    "analysis": f"Error analyzing input: {user_input}",
                    "reasoning": "Using fallback plan due to error",
                    "plan": {
                        "researcher_tasks": [f"Search for {user_input}"],
                        "search_strategy": "Basic web search",
                        "expected_sources": "General web sources",
                        "summarizer_instructions": "Create basic summary"
                    },
                    "next_agent": "researcher"
                },
                "next_agent": "researcher"
            }
    
    def should_continue(self, current_state: Dict[str, Any]) -> bool:
        """
        Determine if the planning phase should continue.
        
        Args:
            current_state: Current state of the system
            
        Returns:
            True if planning should continue, False otherwise
        """
        return current_state.get("status") != "completed"
