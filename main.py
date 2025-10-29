"""
Main entry point for the Multi-Agent Research Assistant.
"""
import uvicorn
from src.api.main import app
from src.config import settings

if __name__ == "__main__":
    print(f"Starting {settings.APP_NAME}")
    print(f"API running on http://{settings.API_HOST}:{settings.API_PORT}")
    print(f"UI running on http://localhost:{settings.UI_PORT}")
    print("=" * 50)
    
    uvicorn.run(
        "src.api.main:app",
        host=settings.API_HOST,
        port=settings.API_PORT,
        reload=settings.DEBUG
    )
