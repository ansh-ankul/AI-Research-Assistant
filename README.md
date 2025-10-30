# 🔬 Multi-Agent Research Assistant

A collaborative multi-agent system built with LangGraph and LangChain that demonstrates reasoning, planning, and collaboration among AI agents for research tasks.

## 🏗️ Architecture

The system consists of three specialized agents that work together:

- **🧠 Planner Agent**: Analyzes research topics and creates execution plans
- **🔍 Researcher Agent**: Searches for relevant sources and extracts information  
- **✍️ Summarizer Agent**: Synthesizes findings into structured summaries

All agents collaborate through a shared **FAISS vector store** for cross-referencing and memory.

## 🚀 Features

- **Multi-Agent Collaboration**: Agents work together with shared memory
- **LangGraph Visualization**: See the DAG execution flow
- **Real-time Progress**: Stream agent reasoning and progress
- **Dual Modes**: Support for academic papers and general articles
- **Cost-Efficient**: Uses GPT-4o-mini for optimal cost/performance
- **Interactive UI**: Streamlit interface with real-time updates
- **REST API**: FastAPI backend for programmatic access

## Images
<img width="1710" height="943" alt="image" src="https://github.com/user-attachments/assets/bd95db82-e2a1-4f15-919e-7be28fb36be4" />


## 📋 Prerequisites

- Python 3.8+
- OpenAI API key
- Git

## 🛠️ Installation

1. **Clone the repository**
   ```bash
   git clone <repository-url>
   cd AI-Research-Assistant
   ```

2. **Create virtual environment**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Set up environment variables**
   ```bash
   cp env.example .env
   # Edit .env and add your OpenAI API key
   ```

5. **Initialize memory directory**
   ```bash
   mkdir -p memory
   ```

## 🚀 Usage

### Option 1: Using the Streamlit UI (Recommended)

1. **Start the API backend**
   ```bash
   python main.py
   ```

2. **Start the Streamlit UI** (in a new terminal)
   ```bash
   python run_ui.py
   ```

3. **Open your browser**
   - Navigate to `http://localhost:8501`
   - Enter a research topic
   - Select mode (academic/general)
   - Click "Start Research"

### Option 2: Using the API directly

1. **Start the API**
   ```bash
   python main.py
   ```

2. **Make API requests**
   ```bash
   # Start research
   curl -X POST "http://localhost:8000/research" \
        -H "Content-Type: application/json" \
        -d '{"topic": "artificial intelligence trends", "mode": "general"}'
   
   # Check status
   curl "http://localhost:8000/research/{request_id}/status"
   
   # Get results
   curl "http://localhost:8000/research/{request_id}/results"
   ```

## 📊 API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | API information |
| `/health` | GET | Health check |
| `/research` | POST | Start new research |
| `/research/{id}/status` | GET | Get research status |
| `/research/{id}/results` | GET | Get research results |
| `/research/{id}/stream` | GET | Stream progress |
| `/memory/stats` | GET | Memory statistics |
| `/memory/search` | GET | Search memory |
| `/memory/clear` | DELETE | Clear memory |

## 🔧 Configuration

Edit `.env` file to configure:

```env
# Required
OPENAI_API_KEY=your-openai-api-key

# Optional
DEBUG=True
LOG_LEVEL=INFO
MAX_SEARCH_RESULTS=5
API_PORT=8000
UI_PORT=8501
```

## 🏗️ Project Structure

```
AI-Research-Assistant/
├── src/
│   ├── agents/           # Agent implementations
│   │   ├── planner.py    # Planner Agent
│   │   ├── researcher.py # Researcher Agent
│   │   └── summarizer.py # Summarizer Agent
│   ├── api/              # FastAPI backend
│   │   └── main.py       # API endpoints
│   ├── ui/               # Streamlit UI
│   │   └── app.py        # UI application
│   ├── memory/           # Shared memory
│   │   └── shared_memory.py # FAISS memory store
│   ├── graph/            # LangGraph workflow
│   │   └── research_graph.py # Workflow definition
│   └── config/           # Configuration
│       └── settings.py   # App settings
├── memory/               # FAISS index storage
├── requirements.txt      # Dependencies
├── main.py              # API entry point
├── run_ui.py            # UI entry point
└── README.md            # This file
```

## 🔄 Workflow Diagram

```mermaid
graph TD
    A[User Input] --> B[Planner Agent]
    B --> C[Researcher Agent]
    C --> D[Summarizer Agent]
    D --> E[Final Summary]
    
    B --> F[Shared Memory]
    C --> F
    D --> F
    
    F --> G[FAISS Vector Store]
    
    style A fill:#e1f5fe
    style B fill:#f3e5f5
    style C fill:#e8f5e8
    style D fill:#fff3e0
    style E fill:#fce4ec
    style F fill:#f1f8e9
    style G fill:#e0f2f1
```

## 🧪 Example Usage

### Research Topic: "Machine Learning in Healthcare"

1. **Planner Agent** analyzes the topic and creates a plan
2. **Researcher Agent** searches for relevant sources:
   - Academic papers from arXiv
   - Healthcare industry reports
   - Research studies and case studies
3. **Summarizer Agent** synthesizes findings into:
   - 3-point executive summary
   - Key findings and insights
   - Important data and statistics
   - Proper citations and sources

## 🔍 Memory Store

The shared memory store enables agents to:
- Store findings with semantic search
- Cross-reference information between agents
- Maintain context across the workflow
- Enable collaborative reasoning

## 🚀 Demo Features

- **Real-time Progress**: See agents working in real-time
- **LangGraph Visualization**: Interactive workflow diagram
- **Memory Search**: Search through agent findings
- **Execution Statistics**: Track agent performance
- **Error Handling**: Graceful error recovery

## 🛠️ Development

### Running Tests
```bash
pytest
```

### Code Formatting
```bash
black src/
flake8 src/
```

### Adding New Agents
1. Create agent class in `src/agents/`
2. Add to workflow in `src/graph/research_graph.py`
3. Update UI in `src/ui/app.py`

## 📝 License

This project is licensed under the MIT License.

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests
5. Submit a pull request

## 📞 Support

For questions or issues, please open a GitHub issue.

---

**Built with ❤️ using LangGraph, LangChain, and Streamlit**
