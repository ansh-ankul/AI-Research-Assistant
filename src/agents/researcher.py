"""
Researcher Agent - Searches for relevant sources and extracts information.
"""
import asyncio
import aiohttp
from typing import Dict, Any, List, Optional
from duckduckgo_search import DDGS
from langchain_openai import ChatOpenAI
from langchain.schema import HumanMessage, SystemMessage
from src.config import settings
from src.memory import shared_memory


class ResearcherAgent:
    """
    Researcher Agent that searches for relevant sources and extracts information.
    Uses DuckDuckGo Search to find sources and stores findings in shared memory.
    """
    
    def __init__(self):
        """Initialize the Researcher Agent."""
        self.llm = ChatOpenAI(
            model=settings.OPENAI_MODEL,
            temperature=settings.TEMPERATURE,
            max_tokens=settings.MAX_TOKENS,
            openai_api_key=settings.OPENAI_API_KEY
        )
        self.ddgs = DDGS()
    
    def search_sources(self, query: str, mode: str = "general", max_results: int = 5) -> List[Dict[str, Any]]:
        """
        Search for relevant sources using DuckDuckGo.
        
        Args:
            query: Search query
            mode: "academic" for research papers, "general" for articles
            max_results: Maximum number of results to return
            
        Returns:
            List of search results with metadata
        """
        try:
            # Adjust search query based on mode
            if mode == "academic":
                search_query = f"{query} site:arxiv.org OR site:scholar.google.com OR site:pubmed.ncbi.nlm.nih.gov"
            else:
                search_query = query
            
            # Perform search
            results = self.ddgs.text(
                search_query,
                max_results=max_results,
                safesearch="moderate"
            )
            
            # Process and clean results
            processed_results = []
            for result in results:
                processed_result = {
                    "title": result.get("title", ""),
                    "url": result.get("href", ""),
                    "snippet": result.get("body", ""),
                    "source": self._extract_source_domain(result.get("href", "")),
                    "relevance_score": 0.0  # Will be calculated later
                }
                processed_results.append(processed_result)
            
            return processed_results
            
        except Exception as e:
            print(f"Error in search: {e}")
            return []
    
    def _extract_source_domain(self, url: str) -> str:
        """Extract domain name from URL."""
        try:
            from urllib.parse import urlparse
            domain = urlparse(url).netloc
            return domain.replace("www.", "")
        except:
            return "unknown"
    
    async def extract_content(self, url: str) -> Optional[str]:
        """
        Extract content from a URL.
        
        Args:
            url: URL to extract content from
            
        Returns:
            Extracted content or None if extraction fails
        """
        try:
            async with aiohttp.ClientSession() as session:
                async with session.get(url, timeout=10) as response:
                    if response.status == 200:
                        content = await response.text()
                        # Simple text extraction (in production, use BeautifulSoup)
                        return content[:2000]  # Limit content length
        except Exception as e:
            print(f"Error extracting content from {url}: {e}")
        return None
    
    def analyze_source(self, source: Dict[str, Any]) -> Dict[str, Any]:
        """
        Analyze a source and extract key information.
        
        Args:
            source: Source information from search
            
        Returns:
            Analyzed source with key information
        """
        system_prompt = """You are a Researcher Agent analyzing a source for research purposes.
        Extract key information from the source including:
        1. Main topic/theme
        2. Key findings or insights
        3. Important data or statistics
        4. Author credibility indicators
        5. Relevance to the research topic

        Be concise but comprehensive. Focus on factual information that would be useful for research."""
        
        human_prompt = f"""Analyze this source:
        Title: {source.get('title', 'N/A')}
        URL: {source.get('url', 'N/A')}
        Snippet: {source.get('snippet', 'N/A')}
        Source: {source.get('source', 'N/A')}

        Extract key information and insights from this source."""
        
        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=human_prompt)
        ]
        
        try:
            response = self.llm.invoke(messages)
            analysis = response.content
            
            return {
                "original_source": source,
                "analysis": analysis,
                "key_points": self._extract_key_points(analysis),
                "relevance_score": self._calculate_relevance(analysis, source.get('snippet', ''))
            }
            
        except Exception as e:
            return {
                "original_source": source,
                "analysis": f"Error analyzing source: {e}",
                "key_points": [],
                "relevance_score": 0.0
            }
    
    def _extract_key_points(self, analysis: str) -> List[str]:
        """Extract key points from analysis text."""
        # Simple extraction - in production, use more sophisticated NLP
        sentences = analysis.split('.')
        key_points = [s.strip() for s in sentences if len(s.strip()) > 20][:5]
        return key_points
    
    def _calculate_relevance(self, analysis: str, snippet: str) -> float:
        """Calculate relevance score for a source."""
        # Simple scoring based on content length and keywords
        content_length = len(analysis) + len(snippet)
        keyword_score = len([word for word in ['research', 'study', 'analysis', 'findings', 'data'] 
                           if word in (analysis + snippet).lower()])
        
        # Normalize to 0-1 scale
        return min(1.0, (content_length / 1000) + (keyword_score * 0.1))
    
    async def research_topic(self, topic: str, mode: str = "general", plan: Dict[str, Any] = None) -> Dict[str, Any]:
        """
        Research a topic by searching for sources and analyzing them.
        
        Args:
            topic: Research topic
            mode: "academic" or "general"
            plan: Execution plan from Planner Agent
            
        Returns:
            Research results with findings stored in shared memory
        """
        try:
            # Search for sources
            search_results = self.search_sources(topic, mode, settings.MAX_SEARCH_RESULTS)
            
            if not search_results:
                return {
                    "agent": "researcher",
                    "status": "error",
                    "error": "No sources found",
                    "findings": [],
                    "next_agent": "summarizer"
                }
            
            # Analyze each source
            findings = []
            for source in search_results:
                analysis = self.analyze_source(source)
                findings.append(analysis)
                
                # Store finding in shared memory
                content = f"Source: {source['title']}\nURL: {source['url']}\nAnalysis: {analysis['analysis']}"
                doc_id = shared_memory.store_finding(
                    content=content,
                    agent_name="researcher",
                    source_url=source['url'],
                    metadata={
                        "title": source['title'],
                        "source_domain": source['source'],
                        "relevance_score": analysis['relevance_score']
                    }
                )
                analysis['doc_id'] = doc_id
            
            # Sort findings by relevance
            findings.sort(key=lambda x: x['relevance_score'], reverse=True)
            
            return {
                "agent": "researcher",
                "status": "completed",
                "findings": findings,
                "total_sources": len(findings),
                "reasoning": f"Found {len(findings)} relevant sources for '{topic}'",
                "next_agent": "summarizer"
            }
            
        except Exception as e:
            return {
                "agent": "researcher",
                "status": "error",
                "error": str(e),
                "findings": [],
                "next_agent": "summarizer"
            }
    
    def should_continue(self, current_state: Dict[str, Any]) -> bool:
        """
        Determine if the research phase should continue.
        
        Args:
            current_state: Current state of the system
            
        Returns:
            True if research should continue, False otherwise
        """
        return current_state.get("status") != "completed"
