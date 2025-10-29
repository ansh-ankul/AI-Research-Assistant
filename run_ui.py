"""
Run the Streamlit UI for the Multi-Agent Research Assistant.
"""
import subprocess
import sys
import os

def main():
    """Run the Streamlit UI."""
    # Change to the src/ui directory
    os.chdir("src/ui")
    
    # Run Streamlit
    subprocess.run([
        sys.executable, "-m", "streamlit", "run", "app.py",
        "--server.port", "8501",
        "--server.address", "0.0.0.0"
    ])

if __name__ == "__main__":
    main()
