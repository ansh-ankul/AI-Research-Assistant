"""
Summarizer Agent - Synthesizes findings into structured summaries.
"""
import pandas as pd
from typing import Dict, Any, List
from langchain_openai import ChatOpenAI
from langchain.schema import HumanMessage, SystemMessage
from src.config import settings
from src.memory import shared_memory


class SummarizerAgent:
    """
    Summarizer Agent that synthesizes findings into structured summaries.
    Retrieves all findings from shared memory and creates coherent summaries.
    """
    
    def __init__(self):
        """Initialize the Summarizer Agent."""
        self.llm = ChatOpenAI(
            model=settings.OPENAI_MODEL,
            temperature=settings.TEMPERATURE,
            max_tokens=settings.MAX_TOKENS,
            openai_api_key=settings.OPENAI_API_KEY
        )
    
    def retrieve_findings(self, agent_filter: str = "researcher") -> List[Dict[str, Any]]:
        """
        Retrieve findings from shared memory.
        
        Args:
            agent_filter: Filter findings by agent name
            
        Returns:
            List of findings from shared memory
        """
        documents = shared_memory.get_all_findings(agent_filter=agent_filter)
        
        findings = []
        for doc in documents:
            finding = {
                "content": doc.page_content,
                "metadata": doc.metadata,
                "agent": doc.metadata.get("agent", "unknown"),
                "source_url": doc.metadata.get("source_url", ""),
                "timestamp": doc.metadata.get("timestamp", "")
            }
            findings.append(finding)
        
        return findings
    
    def create_summary(self, topic: str, findings: List[Dict[str, Any]], mode: str = "general") -> Dict[str, Any]:
        """
        Create a structured summary from findings.
        
        Args:
            topic: Research topic
            findings: List of findings from memory
            mode: "academic" or "general"
            
        Returns:
            Structured summary with key points and citations
        """
        system_prompt = f"""You are a Summarizer Agent creating a structured research summary.
        Your role is to synthesize findings from multiple sources into a coherent, well-structured summary.

        Mode: {mode}
        - If mode is "academic": Focus on research methodology, findings, and academic rigor
        - If mode is "general": Focus on practical insights, key takeaways, and accessible information

        Create a summary with this structure:
        1. Executive Summary (3 key points)
        2. Key Findings (main insights from sources)
        3. Important Data/Statistics (quantitative information)
        4. Sources and Citations (properly formatted)
        5. Recommendations or Next Steps (if applicable)

        Be objective, accurate, and cite sources properly. Use clear, professional language.
        Format the response as a JSON object with the structure above."""

        # Prepare findings text for analysis
        findings_text = self._prepare_findings_text(findings)
        
        human_prompt = f"""Research Topic: {topic}
        Mode: {mode}

        Findings from sources:
        {findings_text}

        Please create a comprehensive, structured summary of these findings."""

        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=human_prompt)
        ]

        try:
            response = self.llm.invoke(messages)
            summary_text = response.content
            
            # Try to extract JSON from the response
            import json
            import re
            
            # Look for JSON in the response
            json_match = re.search(r'\{.*\}', summary_text, re.DOTALL)
            if json_match:
                summary_data = json.loads(json_match.group())
            else:
                # Fallback if JSON parsing fails
                summary_data = self._create_fallback_summary(topic, findings, summary_text)
            
            # Add metadata
            summary_data["metadata"] = {
                "topic": topic,
                "mode": mode,
                "total_sources": len(findings),
                "generated_at": str(pd.Timestamp.now()),
                "agent": "summarizer"
            }
            
            return summary_data
            
        except Exception as e:
            return self._create_fallback_summary(topic, findings, f"Error creating summary: {e}")
    
    def _prepare_findings_text(self, findings: List[Dict[str, Any]]) -> str:
        """Prepare findings text for LLM analysis."""
        findings_text = ""
        for i, finding in enumerate(findings, 1):
            findings_text += f"\n--- Source {i} ---\n"
            findings_text += f"Content: {finding['content'][:500]}...\n"
            findings_text += f"Source URL: {finding['source_url']}\n"
            findings_text += f"Agent: {finding['agent']}\n"
        
        return findings_text
    
    def _create_fallback_summary(self, topic: str, findings: List[Dict[str, Any]], error_msg: str) -> Dict[str, Any]:
        """Create a fallback summary when JSON parsing fails."""
        return {
            "executive_summary": [
                f"Research conducted on: {topic}",
                f"Analyzed {len(findings)} sources",
                "Summary generation completed with basic formatting"
            ],
            "key_findings": [
                finding['content'][:200] + "..." for finding in findings[:3]
            ],
            "important_data": [],
            "sources_and_citations": [
                {
                    "title": finding['metadata'].get('title', 'Unknown'),
                    "url": finding['source_url'],
                    "agent": finding['agent']
                }
                for finding in findings
            ],
            "recommendations": [
                "Review the original sources for detailed information",
                "Consider additional research for comprehensive coverage"
            ],
            "metadata": {
                "topic": topic,
                "mode": "general",
                "total_sources": len(findings),
                "generated_at": str(pd.Timestamp.now()),
                "agent": "summarizer",
                "note": "Fallback summary due to parsing error"
            }
        }
    
    def format_for_display(self, summary: Dict[str, Any]) -> str:
        """
        Format summary for display in UI.
        
        Args:
            summary: Summary data structure
            
        Returns:
            Formatted string for display
        """
        formatted = f"# Research Summary: {summary['metadata']['topic']}\n\n"
        
        # Executive Summary
        if 'executive_summary' in summary:
            formatted += "## Executive Summary\n"
            for i, point in enumerate(summary['executive_summary'], 1):
                formatted += f"{i}. {point}\n"
            formatted += "\n"
        
        # Key Findings
        if 'key_findings' in summary:
            formatted += "## Key Findings\n"
            for i, finding in enumerate(summary['key_findings'], 1):
                formatted += f"{i}. {finding}\n"
            formatted += "\n"
        
        # Important Data
        if 'important_data' in summary and summary['important_data']:
            formatted += "## Important Data & Statistics\n"
            for data in summary['important_data']:
                formatted += f"- {data}\n"
            formatted += "\n"
        
        # Sources
        if 'sources_and_citations' in summary:
            formatted += "## Sources & Citations\n"
            for i, source in enumerate(summary['sources_and_citations'], 1):
                formatted += f"{i}. {source.get('title', 'Unknown Title')}\n"
                formatted += f"   URL: {source.get('url', 'N/A')}\n"
                formatted += f"   Agent: {source.get('agent', 'Unknown')}\n\n"
        
        # Recommendations
        if 'recommendations' in summary and summary['recommendations']:
            formatted += "## Recommendations\n"
            for i, rec in enumerate(summary['recommendations'], 1):
                formatted += f"{i}. {rec}\n"
        
        return formatted
    
    async def summarize_research(self, topic: str, mode: str = "general") -> Dict[str, Any]:
        """
        Main method to summarize research findings.
        
        Args:
            topic: Research topic
            mode: "academic" or "general"
            
        Returns:
            Complete summary with all findings
        """
        try:
            # Retrieve findings from memory
            findings = self.retrieve_findings("researcher")
            
            if not findings:
                return {
                    "agent": "summarizer",
                    "status": "error",
                    "error": "No findings found in memory",
                    "summary": None,
                    "next_agent": None
                }
            
            # Create summary
            summary = self.create_summary(topic, findings, mode)
            
            # Store summary in memory
            summary_content = self.format_for_display(summary)
            doc_id = shared_memory.store_finding(
                content=summary_content,
                agent_name="summarizer",
                metadata={
                    "topic": topic,
                    "mode": mode,
                    "summary_type": "final_summary"
                }
            )
            
            return {
                "agent": "summarizer",
                "status": "completed",
                "summary": summary,
                "formatted_summary": summary_content,
                "doc_id": doc_id,
                "reasoning": f"Created comprehensive summary from {len(findings)} sources",
                "next_agent": None
            }
            
        except Exception as e:
            return {
                "agent": "summarizer",
                "status": "error",
                "error": str(e),
                "summary": None,
                "next_agent": None
            }
    
    def should_continue(self, current_state: Dict[str, Any]) -> bool:
        """
        Determine if the summarization phase should continue.
        
        Args:
            current_state: Current state of the system
            
        Returns:
            True if summarization should continue, False otherwise
        """
        return current_state.get("status") != "completed"
