"""
Configuration settings for the Multi-Agent Research Assistant.
"""
import os
from typing import Optional
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

class Settings:
    """Application settings loaded from environment variables."""
    
    # OpenAI Configuration
    OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "")
    OPENAI_MODEL: str = "gpt-4o-mini"  # Cost-efficient model
    EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
    
    # Model Parameters
    TEMPERATURE: float = 0.7
    MAX_TOKENS: int = 2000
    
    # Memory Configuration
    MEMORY_INDEX_PATH: str = os.getenv("MEMORY_INDEX_PATH", "./memory/faiss_index")
    
    # Search Configuration
    MAX_SEARCH_RESULTS: int = int(os.getenv("MAX_SEARCH_RESULTS", "5"))
    SEARCH_TIMEOUT: int = int(os.getenv("SEARCH_TIMEOUT", "30"))
    
    # API Configuration
    API_HOST: str = os.getenv("API_HOST", "0.0.0.0")
    API_PORT: int = int(os.getenv("API_PORT", "8000"))
    UI_PORT: int = int(os.getenv("UI_PORT", "8501"))
    
    # Application Configuration
    APP_NAME: str = os.getenv("APP_NAME", "Multi-Agent Research Assistant")
    DEBUG: bool = os.getenv("DEBUG", "True").lower() == "true"
    LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO")
    
    # Optional APIs
    SERPER_API_KEY: Optional[str] = os.getenv("SERPER_API_KEY")
    
    def validate(self) -> None:
        """Validate required configuration."""
        if not self.OPENAI_API_KEY:
            raise ValueError("OPENAI_API_KEY is required. Please set it in your .env file.")
        
        if not os.path.exists("memory"):
            os.makedirs("memory", exist_ok=True)

# Global settings instance
settings = Settings()

# Validate settings on import
try:
    settings.validate()
except ValueError as e:
    print(f"Configuration error: {e}")
    print("Please create a .env file with your OpenAI API key.")
