"""
Quick test to verify the Multi-Agent Research Assistant setup.
"""
import os
import sys
import importlib

def test_imports():
    """Test that all required modules can be imported."""
    print("🧪 Testing imports...")
    
    try:
        # Test core imports
        import pandas as pd
        import numpy as np
        import faiss
        print("✅ Core dependencies imported successfully")
        
        # Test LangChain imports
        from langchain_openai import ChatOpenAI, OpenAIEmbeddings
        from langchain.schema import Document, HumanMessage, SystemMessage
        print("✅ LangChain imports successful")
        
        # Test LangGraph imports
        from langgraph.graph import StateGraph, END
        print("✅ LangGraph imports successful")
        
        # Test FastAPI imports
        from fastapi import FastAPI
        print("✅ FastAPI imports successful")
        
        # Test Streamlit imports
        import streamlit as st
        print("✅ Streamlit imports successful")
        
        # Test project imports
        from src.config import settings
        from src.memory import shared_memory
        from src.agents import PlannerAgent, ResearcherAgent, SummarizerAgent
        from src.graph import research_workflow
        print("✅ Project modules imported successfully")
        
        return True
        
    except ImportError as e:
        print(f"❌ Import error: {e}")
        return False

def test_configuration():
    """Test configuration setup."""
    print("\n🔧 Testing configuration...")
    
    try:
        from src.config import settings
        
        # Check if API key is set
        if settings.OPENAI_API_KEY:
            print("✅ OpenAI API key is configured")
        else:
            print("⚠️  OpenAI API key not set (will use placeholder)")
        
        print(f"✅ Model: {settings.OPENAI_MODEL}")
        print(f"✅ Embedding model: {settings.EMBEDDING_MODEL}")
        print(f"✅ Max search results: {settings.MAX_SEARCH_RESULTS}")
        
        return True
        
    except Exception as e:
        print(f"❌ Configuration error: {e}")
        return False

def test_memory_store():
    """Test memory store initialization."""
    print("\n🧠 Testing memory store...")
    
    try:
        from src.memory import shared_memory
        
        # Test basic operations
        stats = shared_memory.get_stats()
        print(f"✅ Memory store initialized: {stats['total_documents']} documents")
        
        return True
        
    except Exception as e:
        print(f"❌ Memory store error: {e}")
        return False

def test_agents():
    """Test agent initialization."""
    print("\n🤖 Testing agents...")
    
    try:
        from src.agents import PlannerAgent, ResearcherAgent, SummarizerAgent
        
        # Initialize agents
        planner = PlannerAgent()
        researcher = ResearcherAgent()
        summarizer = SummarizerAgent()
        
        print("✅ All agents initialized successfully")
        
        return True
        
    except Exception as e:
        print(f"❌ Agent initialization error: {e}")
        return False

def test_workflow():
    """Test workflow initialization."""
    print("\n🔄 Testing workflow...")
    
    try:
        from src.graph import research_workflow
        
        # Test workflow creation
        graph = research_workflow.graph
        print("✅ LangGraph workflow initialized successfully")
        
        # Test visualization
        viz = research_workflow.get_graph_visualization()
        print("✅ Workflow visualization generated")
        
        return True
        
    except Exception as e:
        print(f"❌ Workflow error: {e}")
        return False

def main():
    """Run all tests."""
    print("🔬 Multi-Agent Research Assistant - Setup Test")
    print("=" * 60)
    
    tests = [
        test_imports,
        test_configuration,
        test_memory_store,
        test_agents,
        test_workflow
    ]
    
    passed = 0
    total = len(tests)
    
    for test in tests:
        if test():
            passed += 1
        print()
    
    print("=" * 60)
    print(f"📊 Test Results: {passed}/{total} tests passed")
    
    if passed == total:
        print("🎉 All tests passed! The setup is working correctly.")
        print("\nNext steps:")
        print("1. Set your OpenAI API key in .env file")
        print("2. Run: python main.py (to start the API)")
        print("3. Run: python run_ui.py (to start the UI)")
    else:
        print("❌ Some tests failed. Please check the errors above.")
        print("Try running: pip install -r requirements.txt")

if __name__ == "__main__":
    main()
