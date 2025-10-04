# Agentic RAG System

A powerful Retrieval-Augmented Generation (RAG) system built with CrewAI, ChromaDB, and Google Gemini. This system provides intelligent responses by searching across multiple knowledge bases including product catalogs, support documentation, and order information.

## 🌟 Features

- **Multi-Source Knowledge Retrieval**: Search across product catalogs, support knowledge base, and order information
- **Intelligent Routing**: Automatically determines which knowledge base to search based on the query
- **Natural Language Responses**: Provides human-friendly answers using Google Gemini
- **Vector Search**: Uses ChromaDB and sentence transformers for semantic similarity search
- **Interactive & Programmatic**: Supports both command-line interface and programmatic access
- **Modular Architecture**: Clean separation of concerns with reusable components

## 🚀 Quick Start

### Prerequisites

- Python 3.8 or higher
- Google Gemini API key ([Get one here](https://makersuite.google.com/app/apikey))

### Installation

1. **Clone or download the project files**

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Set up environment variables**:
   - Copy `.env` file and add your Google Gemini API key:
   ```bash
   GOOGLE_API_KEY=your_gemini_api_key_here
   ```

4. **Initialize the system**:
   ```bash
   python data_loader.py --init
   ```
   This will create sample data and initialize the vector stores.

5. **Run the system**:
   ```bash
   # Interactive mode
   python main.py
   
   # Single query mode
   python main.py "What products do you have?"
   ```

## 📁 Project Structure

```
single-agent-agentic-rag/
├── .env                    # Environment configuration
├── requirements.txt        # Python dependencies
├── main.py                # Main application runner
├── agent_config.py        # CrewAI agent and crew configuration
├── data_loader.py         # Data loading and initialization
├── embeddings.py          # Text embedding utilities
├── rag_tools.py          # RAG search tools for agents
├── vector_store.py       # ChromaDB vector store management
├── catalog.csv           # Sample product catalog data
├── support_kb.csv        # Sample support knowledge base
├── orders.csv           # Sample order information
└── README.md            # This file
```

## 🔧 Configuration

### Environment Variables

Configure the system using the `.env` file:

```bash
# Required
GOOGLE_API_KEY=your_gemini_api_key_here

# Optional (defaults shown)
EMBEDDING_MODEL=mixedbread-ai/mxbai-embed-large-v1
LLM_MODEL=gemini/gemini-2.5-flash
CHROMA_DB_PATH=chroma_multi_store
```

### Data Sources

The system searches across three knowledge bases:

1. **Product Catalog** (`catalog.csv`): Product information, prices, availability
2. **Support Knowledge Base** (`support_kb.csv`): FAQ, policies, procedures
3. **Order Information** (`orders.csv`): Customer orders, status, history

## 💻 Usage

### Interactive Mode

Run the system in interactive mode for multi-turn conversations:

```bash
python main.py
```

Example interaction:
```
🤖 Welcome to the Agentic RAG System!
💬 Your question: What products do you have?
📝 Answer: We have several products available including wireless mouse, gaming keyboard, noise cancelling headphones, 4K monitor, and laptop stand...
```

### Single Query Mode

Run a single query from the command line:

```bash
python main.py "How do I return a product?"
```

### Programmatic Usage

Use the system in your Python code:

```python
from main import run_query

# Process a query
answer = run_query("What's the status of my order?")
print(answer)
```

### Data Management

Initialize or recreate sample data:

```bash
# Create sample CSV files
python data_loader.py --sample

# Show data summary
python data_loader.py --summary

# Initialize vector stores
python data_loader.py --init

# Force recreate sample data and initialize
python data_loader.py --init --force
```

## 🎯 Example Queries

The system can handle various types of queries:

**Product Catalog Queries:**
- "What products do you have?"
- "Do you have any gaming accessories?"
- "What's the price of the 4K monitor?"
- "Are there any smart TV products available?"

**Support Queries:**
- "How do I redeem a voucher?"
- "What payment methods do you accept?"
- "What's your return policy?"
- "Do you offer student discounts?"

**Order Queries:**
- "What's the status of order 5007?"
- "Which products did Chris Johnson order?"
- "Show me Alice Smith's orders"
- "What orders are currently processing?"

## 🏗️ Architecture

### Components

1. **Embeddings Module** (`embeddings.py`): Manages text embeddings using SentenceTransformers
2. **Vector Store** (`vector_store.py`): Handles ChromaDB operations and similarity search
3. **RAG Tools** (`rag_tools.py`): CrewAI tools for searching different knowledge bases
4. **Agent Configuration** (`agent_config.py`): CrewAI agent and crew setup with Gemini
5. **Data Loader** (`data_loader.py`): Data initialization and management utilities
6. **Main Application** (`main.py`): Command-line interface and application entry point

### Flow

1. User submits a query
2. RAG Router Agent analyzes the query
3. Agent selects appropriate knowledge base (catalog/support/orders)
4. Vector search finds relevant information
5. Gemini generates natural language response
6. Response is returned to user

## 🔍 Customization

### Adding New Data Sources

1. Create a new CSV file with your data
2. Add loading logic in `data_loader.py`
3. Create a new search tool in `rag_tools.py`
4. Update vector store initialization in `vector_store.py`

### Changing the LLM

Update the `agent_config.py` file to use different language models:

```python
# Example: Using OpenAI instead of Gemini
from langchain_openai import ChatOpenAI

def get_llm():
    return ChatOpenAI(model_name="gpt-4", temperature=0.3)
```

### Modifying Embedding Models

Change the embedding model in the `.env` file:

```bash
EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
```

## 🛠️ Troubleshooting

### Common Issues

1. **"GOOGLE_API_KEY not found"**
   - Make sure you've set your Gemini API key in the `.env` file

2. **"ChromaDB initialization failed"**
   - Check write permissions in the project directory
   - Try deleting the `chroma_multi_store` folder and reinitializing

3. **"Embedding model download issues"**
   - Ensure you have internet connection for the first run
   - Try using a smaller model like `all-MiniLM-L6-v2`

4. **"No results found"**
   - Make sure data has been initialized: `python data_loader.py --init`
   - Check that CSV files exist and contain data

### Debug Mode

Run with verbose output to see detailed logs:

```bash
python main.py --info  # Show system configuration
```

## 📝 Requirements

See `requirements.txt` for complete dependencies. Key packages:

- `chromadb`: Vector database
- `crewai`: Multi-agent framework
- `sentence-transformers`: Text embeddings
- `langchain-google-genai`: Google Gemini integration
- `pandas`: Data manipulation
- `python-dotenv`: Environment management

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Test thoroughly
5. Submit a pull request

## 📄 License

This project is open source and available under the MIT License.

## 🆘 Support

If you encounter issues:

1. Check the troubleshooting section above
2. Ensure all dependencies are installed correctly
3. Verify your Google Gemini API key is valid
4. Check that data initialization completed successfully

For additional help, review the code comments and docstrings in each module.

---

**Happy RAG-ing! 🤖✨**