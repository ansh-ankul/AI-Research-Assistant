"""
Streamlit UI for the Multi-Agent Research Assistant.
Provides an interactive interface for research tasks.
"""
import streamlit as st
import requests
import json
import time
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime
from typing import Dict, Any, Optional
import asyncio
import threading


# Page configuration
st.set_page_config(
    page_title="Multi-Agent Research Assistant",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# API configuration
API_BASE_URL = "http://localhost:8000"


def make_api_request(endpoint: str, method: str = "GET", data: Optional[Dict] = None) -> Dict[str, Any]:
    """Make API request to the backend."""
    try:
        url = f"{API_BASE_URL}{endpoint}"
        
        if method == "GET":
            response = requests.get(url)
        elif method == "POST":
            response = requests.post(url, json=data)
        elif method == "DELETE":
            response = requests.delete(url)
        else:
            raise ValueError(f"Unsupported method: {method}")
        
        response.raise_for_status()
        return response.json()
    
    except requests.exceptions.RequestException as e:
        st.error(f"API request failed: {e}")
        return {"error": str(e)}


def display_agent_progress(execution_log: list) -> None:
    """Display agent execution progress."""
    if not execution_log:
        return
    
    st.subheader("🤖 Agent Execution Progress")
    
    # Create progress timeline
    for i, log_entry in enumerate(execution_log):
        agent = log_entry.get("agent", "unknown")
        status = log_entry.get("status", "unknown")
        reasoning = log_entry.get("reasoning", "")
        timestamp = log_entry.get("timestamp", "")
        
        # Status color
        if status == "completed":
            status_color = "🟢"
        elif status == "error":
            status_color = "🔴"
        else:
            status_color = "🟡"
        
        with st.expander(f"{status_color} {agent.title()} Agent - {status.title()}"):
            st.write(f"**Reasoning:** {reasoning}")
            st.write(f"**Timestamp:** {timestamp}")
            
            # Agent-specific details
            if agent == "researcher" and "findings_count" in log_entry:
                st.write(f"**Sources Found:** {log_entry['findings_count']}")
            elif agent == "summarizer" and "summary_created" in log_entry:
                st.write(f"**Summary Created:** {'Yes' if log_entry['summary_created'] else 'No'}")


def display_research_summary(summary: Dict[str, Any]) -> None:
    """Display the research summary."""
    if not summary:
        st.warning("No summary available")
        return
    
    st.subheader("📋 Research Summary")
    
    # Executive Summary
    if "executive_summary" in summary:
        st.write("### Executive Summary")
        for i, point in enumerate(summary["executive_summary"], 1):
            st.write(f"{i}. {point}")
        st.write("---")
    
    # Key Findings
    if "key_findings" in summary:
        st.write("### Key Findings")
        for i, finding in enumerate(summary["key_findings"], 1):
            st.write(f"{i}. {finding}")
        st.write("---")
    
    # Important Data
    if "important_data" in summary and summary["important_data"]:
        st.write("### Important Data & Statistics")
        for data in summary["important_data"]:
            st.write(f"• {data}")
        st.write("---")
    
    # Sources
    if "sources_and_citations" in summary:
        st.write("### Sources & Citations")
        for i, source in enumerate(summary["sources_and_citations"], 1):
            st.write(f"**{i}. {source.get('title', 'Unknown Title')}**")
            st.write(f"   URL: {source.get('url', 'N/A')}")
            st.write(f"   Agent: {source.get('agent', 'Unknown')}")
            st.write("")


def display_memory_stats() -> None:
    """Display memory store statistics."""
    stats = make_api_request("/memory/stats")
    
    if "error" in stats:
        st.error(f"Failed to load memory stats: {stats['error']}")
        return
    
    st.subheader("🧠 Memory Store Statistics")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Total Documents", stats.get("total_documents", 0))
    
    with col2:
        st.metric("Index Size", stats.get("index_size", 0))
    
    with col3:
        agent_counts = stats.get("agent_counts", {})
        st.metric("Active Agents", len(agent_counts))
    
    # Agent distribution chart
    if agent_counts:
        fig = px.pie(
            values=list(agent_counts.values()),
            names=list(agent_counts.keys()),
            title="Document Distribution by Agent"
        )
        st.plotly_chart(fig, use_container_width=True)


def display_workflow_diagram() -> None:
    """Display the LangGraph workflow diagram."""
    st.subheader("🔄 Workflow Diagram")
    
    # Create a simple workflow diagram using Plotly
    fig = go.Figure()
    
    # Define nodes
    nodes = [
        {"name": "User Input", "x": 0, "y": 0, "color": "#e1f5fe"},
        {"name": "Planner Agent", "x": 1, "y": 0, "color": "#f3e5f5"},
        {"name": "Researcher Agent", "x": 2, "y": 0, "color": "#e8f5e8"},
        {"name": "Summarizer Agent", "x": 3, "y": 0, "color": "#fff3e0"},
        {"name": "Final Summary", "x": 4, "y": 0, "color": "#fce4ec"},
        {"name": "Shared Memory", "x": 1.5, "y": -1, "color": "#f1f8e9"},
        {"name": "FAISS Store", "x": 2.5, "y": -1, "color": "#e0f2f1"}
    ]
    
    # Add nodes
    for node in nodes:
        fig.add_trace(go.Scatter(
            x=[node["x"]],
            y=[node["y"]],
            mode="markers+text",
            marker=dict(
                size=50,
                color=node["color"],
                line=dict(width=2, color="black")
            ),
            text=node["name"],
            textposition="middle center",
            showlegend=False
        ))
    
    # Add edges
    edges = [
        (0, 1), (1, 2), (2, 3), (3, 4),  # Main flow
        (1, 5), (2, 5), (3, 5),  # Memory connections
        (5, 6)  # Memory to FAISS
    ]
    
    for start, end in edges:
        fig.add_trace(go.Scatter(
            x=[nodes[start]["x"], nodes[end]["x"]],
            y=[nodes[start]["y"], nodes[end]["y"]],
            mode="lines",
            line=dict(color="black", width=2),
            showlegend=False
        ))
    
    fig.update_layout(
        title="Multi-Agent Research Workflow",
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        plot_bgcolor="white",
        height=400
    )
    
    st.plotly_chart(fig, use_container_width=True)


def main():
    """Main Streamlit application."""
    st.title("🔬 Multi-Agent Research Assistant")
    st.markdown("Collaborative research using LangGraph agents with shared memory")
    
    # Sidebar
    with st.sidebar:
        st.header("⚙️ Configuration")
        
        # Research mode
        mode = st.selectbox(
            "Research Mode",
            ["general", "academic"],
            help="Choose between general articles or academic papers"
        )
        
        # Memory management
        st.header("🧠 Memory Management")
        
        if st.button("Clear Memory Store"):
            result = make_api_request("/memory/clear", "DELETE")
            if "error" not in result:
                st.success("Memory store cleared!")
            else:
                st.error(f"Failed to clear memory: {result['error']}")
        
        if st.button("Refresh Memory Stats"):
            st.rerun()
        
        # Display memory stats
        display_memory_stats()
    
    # Main content
    tab1, tab2, tab3, tab4 = st.tabs(["🔍 Research", "📊 Progress", "🔄 Workflow", "🔍 Memory Search"])
    
    with tab1:
        st.header("Start New Research")
        
        # Research input
        topic = st.text_input(
            "Research Topic",
            placeholder="Enter a research topic or paste a paper URL...",
            help="Enter any research topic or paste a URL to analyze"
        )
        
        col1, col2 = st.columns([1, 4])
        
        with col1:
            start_research = st.button("🚀 Start Research", type="primary")
        
        with col2:
            if st.button("🔄 Refresh Status"):
                st.rerun()
        
        if start_research and topic:
            # Start research
            with st.spinner("Starting research..."):
                result = make_api_request("/research", "POST", {
                    "topic": topic,
                    "mode": mode
                })
                
                if "error" not in result:
                    request_id = result["request_id"]
                    st.success(f"Research started! Request ID: {request_id}")
                    
                    # Store request ID in session state
                    st.session_state.current_request_id = request_id
                    st.session_state.research_topic = topic
                    st.session_state.research_mode = mode
                else:
                    st.error(f"Failed to start research: {result['error']}")
        
        # Display current research if available
        if "current_request_id" in st.session_state:
            st.subheader("Current Research")
            st.write(f"**Topic:** {st.session_state.get('research_topic', 'N/A')}")
            st.write(f"**Mode:** {st.session_state.get('research_mode', 'N/A')}")
            st.write(f"**Request ID:** {st.session_state['current_request_id']}")
    
    with tab2:
        st.header("Research Progress")
        
        if "current_request_id" not in st.session_state:
            st.info("No active research. Start a new research task in the Research tab.")
        else:
            request_id = st.session_state["current_request_id"]
            
            # Get research status
            status_result = make_api_request(f"/research/{request_id}/status")
            
            if "error" not in status_result:
                st.write(f"**Status:** {status_result['status'].title()}")
                st.write(f"**Created:** {status_result['created_at']}")
                
                if status_result.get("completed_at"):
                    st.write(f"**Completed:** {status_result['completed_at']}")
                
                if status_result.get("error_message"):
                    st.error(f"Error: {status_result['error_message']}")
                
                # Get results if completed
                if status_result["status"] in ["completed", "error"]:
                    results_result = make_api_request(f"/research/{request_id}/results")
                    
                    if "error" not in results_result:
                        results = results_result.get("results", {})
                        
                        # Display execution log
                        display_agent_progress(results.get("execution_log", []))
                        
                        # Display final summary
                        if results.get("final_summary"):
                            display_research_summary(results["final_summary"])
                        
                        # Display execution stats
                        if "execution_log" in results:
                            st.subheader("📈 Execution Statistics")
                            
                            total_agents = len(results["execution_log"])
                            successful_agents = len([
                                log for log in results["execution_log"] 
                                if log.get("status") == "completed"
                            ])
                            
                            col1, col2 = st.columns(2)
                            with col1:
                                st.metric("Total Agents", total_agents)
                            with col2:
                                st.metric("Successful", successful_agents)
            else:
                st.error(f"Failed to get status: {status_result['error']}")
    
    with tab3:
        st.header("Workflow Visualization")
        display_workflow_diagram()
        
        st.subheader("Workflow Description")
        st.markdown("""
        The Multi-Agent Research Assistant uses a collaborative workflow:
        
        1. **🧠 Planner Agent**: Analyzes the research topic and creates an execution plan
        2. **🔍 Researcher Agent**: Searches for relevant sources and extracts information
        3. **✍️ Summarizer Agent**: Synthesizes findings into a structured summary
        
        All agents share findings through a **FAISS vector store** for cross-referencing and collaboration.
        """)
    
    with tab4:
        st.header("Memory Search")
        
        search_query = st.text_input("Search Memory", placeholder="Enter search query...")
        k = st.slider("Number of Results", 1, 10, 5)
        agent_filter = st.selectbox("Filter by Agent", ["All", "planner", "researcher", "summarizer"])
        
        if st.button("🔍 Search") and search_query:
            with st.spinner("Searching memory..."):
                filter_value = None if agent_filter == "All" else agent_filter
                results = make_api_request(f"/memory/search?query={search_query}&k={k}&agent_filter={filter_value}")
                
                if "error" not in results:
                    st.write(f"Found {results['total_results']} results")
                    
                    for i, result in enumerate(results["results"], 1):
                        with st.expander(f"Result {i} (Score: {result['similarity_score']:.3f})"):
                            st.write("**Content:**")
                            st.write(result["content"])
                            st.write("**Metadata:**")
                            st.json(result["metadata"])
                else:
                    st.error(f"Search failed: {results['error']}")


if __name__ == "__main__":
    main()
