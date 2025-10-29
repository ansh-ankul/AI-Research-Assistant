"""
FastAPI backend for the Multi-Agent Research Assistant.
Provides REST API endpoints for research functionality.
"""
import asyncio
from typing import Dict, Any, Optional
from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
import json
import uuid
from datetime import datetime

from src.graph import research_workflow
from src.memory import shared_memory
from src.config import settings


# Pydantic models
class ResearchRequest(BaseModel):
    topic: str
    mode: str = "general"  # "academic" or "general"


class ResearchResponse(BaseModel):
    request_id: str
    status: str
    topic: str
    mode: str
    results: Optional[Dict[str, Any]] = None
    error_message: Optional[str] = None
    created_at: str
    completed_at: Optional[str] = None


class MemoryStatsResponse(BaseModel):
    total_documents: int
    index_size: int
    agent_counts: Dict[str, int]


# Initialize FastAPI app
app = FastAPI(
    title="Multi-Agent Research Assistant API",
    description="API for collaborative research using LangGraph agents",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify actual origins
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# In-memory storage for research requests (in production, use a database)
research_requests: Dict[str, Dict[str, Any]] = {}


@app.get("/")
async def root():
    """Root endpoint with API information."""
    return {
        "message": "Multi-Agent Research Assistant API",
        "version": "1.0.0",
        "status": "running",
        "endpoints": {
            "research": "/research",
            "status": "/research/{request_id}/status",
            "results": "/research/{request_id}/results",
            "memory": "/memory/stats",
            "health": "/health"
        }
    }


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
        "memory_stats": shared_memory.get_stats()
    }


@app.post("/research", response_model=ResearchResponse)
async def start_research(request: ResearchRequest, background_tasks: BackgroundTasks):
    """
    Start a new research task.
    
    Args:
        request: Research request with topic and mode
        background_tasks: FastAPI background tasks
        
    Returns:
        Research response with request ID
    """
    # Generate unique request ID
    request_id = str(uuid.uuid4())
    
    # Validate mode
    if request.mode not in ["academic", "general"]:
        raise HTTPException(
            status_code=400,
            detail="Mode must be 'academic' or 'general'"
        )
    
    # Create initial request record
    research_requests[request_id] = {
        "request_id": request_id,
        "status": "running",
        "topic": request.topic,
        "mode": request.mode,
        "results": None,
        "error_message": None,
        "created_at": datetime.now().isoformat(),
        "completed_at": None
    }
    
    # Start research in background
    background_tasks.add_task(
        run_research_task,
        request_id,
        request.topic,
        request.mode
    )
    
    return ResearchResponse(
        request_id=request_id,
        status="running",
        topic=request.topic,
        mode=request.mode,
        created_at=research_requests[request_id]["created_at"]
    )


async def run_research_task(request_id: str, topic: str, mode: str):
    """
    Run the research task in the background.
    
    Args:
        request_id: Unique request identifier
        topic: Research topic
        mode: Research mode
    """
    try:
        # Run the research workflow
        results = await research_workflow.run_research(topic, mode)
        
        # Update request record
        research_requests[request_id].update({
            "status": results["status"],
            "results": results,
            "completed_at": datetime.now().isoformat()
        })
        
        if results["status"] == "error":
            research_requests[request_id]["error_message"] = results.get("error_message")
            
    except Exception as e:
        # Handle unexpected errors
        research_requests[request_id].update({
            "status": "error",
            "error_message": f"Unexpected error: {str(e)}",
            "completed_at": datetime.now().isoformat()
        })


@app.get("/research/{request_id}/status")
async def get_research_status(request_id: str):
    """
    Get the status of a research request.
    
    Args:
        request_id: Unique request identifier
        
    Returns:
        Current status of the research request
    """
    if request_id not in research_requests:
        raise HTTPException(status_code=404, detail="Request not found")
    
    request_data = research_requests[request_id]
    
    return {
        "request_id": request_id,
        "status": request_data["status"],
        "topic": request_data["topic"],
        "mode": request_data["mode"],
        "created_at": request_data["created_at"],
        "completed_at": request_data["completed_at"],
        "error_message": request_data.get("error_message")
    }


@app.get("/research/{request_id}/results")
async def get_research_results(request_id: str):
    """
    Get the results of a completed research request.
    
    Args:
        request_id: Unique request identifier
        
    Returns:
        Research results
    """
    if request_id not in research_requests:
        raise HTTPException(status_code=404, detail="Request not found")
    
    request_data = research_requests[request_id]
    
    if request_data["status"] == "running":
        raise HTTPException(status_code=202, detail="Research still in progress")
    
    return {
        "request_id": request_id,
        "status": request_data["status"],
        "topic": request_data["topic"],
        "mode": request_data["mode"],
        "results": request_data["results"],
        "error_message": request_data.get("error_message"),
        "created_at": request_data["created_at"],
        "completed_at": request_data["completed_at"]
    }


@app.get("/research/{request_id}/stream")
async def stream_research_progress(request_id: str):
    """
    Stream real-time progress of a research request.
    
    Args:
        request_id: Unique request identifier
        
    Returns:
        Server-sent events stream
    """
    if request_id not in research_requests:
        raise HTTPException(status_code=404, detail="Request not found")
    
    async def generate_progress():
        """Generate progress updates."""
        while True:
            request_data = research_requests[request_id]
            
            # Send current status
            yield f"data: {json.dumps({
                'request_id': request_id,
                'status': request_data['status'],
                'current_agent': request_data['results'].get('current_agent') if request_data['results'] else None,
                'execution_log': request_data['results'].get('execution_log', []) if request_data['results'] else [],
                'timestamp': datetime.now().isoformat()
            })}\n\n"
            
            # If completed or errored, send final update and break
            if request_data["status"] in ["completed", "error"]:
                yield f"data: {json.dumps({
                    'request_id': request_id,
                    'status': request_data['status'],
                    'final': True,
                    'results': request_data['results'],
                    'error_message': request_data.get('error_message'),
                    'timestamp': datetime.now().isoformat()
                })}\n\n"
                break
            
            # Wait before next update
            await asyncio.sleep(2)
    
    return StreamingResponse(
        generate_progress(),
        media_type="text/plain",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
        }
    )


@app.get("/memory/stats", response_model=MemoryStatsResponse)
async def get_memory_stats():
    """
    Get statistics about the shared memory store.
    
    Returns:
        Memory statistics
    """
    stats = shared_memory.get_stats()
    return MemoryStatsResponse(**stats)


@app.delete("/memory/clear")
async def clear_memory():
    """
    Clear all data from the shared memory store.
    
    Returns:
        Confirmation message
    """
    shared_memory.clear_memory()
    return {"message": "Memory store cleared successfully"}


@app.get("/memory/search")
async def search_memory(query: str, k: int = 5, agent_filter: Optional[str] = None):
    """
    Search the shared memory store.
    
    Args:
        query: Search query
        k: Number of results to return
        agent_filter: Optional filter by agent name
        
    Returns:
        Search results
    """
    results = shared_memory.search_similar(query, k, agent_filter)
    
    return {
        "query": query,
        "results": [
            {
                "content": doc.page_content,
                "metadata": doc.metadata,
                "similarity_score": score
            }
            for doc, score in results
        ],
        "total_results": len(results)
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "src.api.main:app",
        host=settings.API_HOST,
        port=settings.API_PORT,
        reload=settings.DEBUG
    )
