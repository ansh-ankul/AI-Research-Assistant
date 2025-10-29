"""
Demo script for the Multi-Agent Research Assistant.
Shows the system in action with a sample research topic.
"""
import asyncio
import json
from src.graph import research_workflow
from src.config import settings

async def run_demo():
    """Run a demonstration of the research assistant."""
    print("🔬 Multi-Agent Research Assistant Demo")
    print("=" * 50)
    
    # Demo research topic
    topic = "artificial intelligence in healthcare"
    mode = "general"
    
    print(f"Research Topic: {topic}")
    print(f"Mode: {mode}")
    print("\nStarting research workflow...")
    print("-" * 30)
    
    try:
        # Run the research workflow
        results = await research_workflow.run_research(topic, mode)
        
        # Display results
        print(f"\nStatus: {results['status']}")
        
        if results['status'] == 'completed':
            print("\n🎉 Research completed successfully!")
            
            # Show execution log
            print("\n📋 Execution Log:")
            for log in results.get('execution_log', []):
                agent = log.get('agent', 'unknown')
                status = log.get('status', 'unknown')
                reasoning = log.get('reasoning', '')
                print(f"  {agent.title()}: {status} - {reasoning}")
            
            # Show final summary
            if results.get('final_summary'):
                summary = results['final_summary']
                print("\n📄 Final Summary:")
                print("-" * 20)
                
                if 'executive_summary' in summary:
                    print("Executive Summary:")
                    for i, point in enumerate(summary['executive_summary'], 1):
                        print(f"  {i}. {point}")
                    print()
                
                if 'key_findings' in summary:
                    print("Key Findings:")
                    for i, finding in enumerate(summary['key_findings'], 1):
                        print(f"  {i}. {finding}")
                    print()
                
                if 'sources_and_citations' in summary:
                    print("Sources:")
                    for i, source in enumerate(summary['sources_and_citations'], 1):
                        print(f"  {i}. {source.get('title', 'Unknown')}")
                        print(f"     URL: {source.get('url', 'N/A')}")
                        print()
            
            # Show execution stats
            stats = research_workflow.get_execution_stats(results)
            print("📊 Execution Statistics:")
            print(f"  Total agents executed: {stats['total_agents_executed']}")
            print(f"  Successful agents: {stats['successful_agents']}")
            print(f"  Sources found: {stats.get('sources_found', 0)}")
            print(f"  Memory documents: {stats['memory_stats']['total_documents']}")
            
        else:
            print(f"\n❌ Research failed: {results.get('error_message', 'Unknown error')}")
            
    except Exception as e:
        print(f"\n❌ Demo failed: {e}")
        print("Make sure you have:")
        print("1. Set your OpenAI API key in .env file")
        print("2. Installed all dependencies: pip install -r requirements.txt")

def main():
    """Main demo function."""
    print("This demo will run a sample research task.")
    print("Make sure you have set your OpenAI API key in the .env file.")
    print()
    
    # Check if API key is set
    if not settings.OPENAI_API_KEY:
        print("⚠️  Warning: OpenAI API key not set in .env file")
        print("The demo will not work without a valid API key.")
        print()
    
    response = input("Continue with demo? (y/n): ").lower().strip()
    
    if response in ['y', 'yes']:
        asyncio.run(run_demo())
    else:
        print("Demo cancelled.")

if __name__ == "__main__":
    main()
