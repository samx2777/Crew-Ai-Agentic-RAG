"""
Main application runner for the Agentic RAG system.
Provides both command-line interface and programmatic access.
"""

import os
import sys
from dotenv import load_dotenv
from agent_config import process_query, validate_configuration


def main():
    """Main application entry point."""
    
    # Load environment variables
    load_dotenv()
    
    # Validate configuration
    try:
        validate_configuration()
        print("Configuration validated successfully")
    except Exception as e:
        print(f"Configuration error: {e}")
        print("Please check your .env file and ensure GOOGLE_API_KEY is set.")
        sys.exit(1)
    
    # Check for command line arguments
    if len(sys.argv) > 1:
        # Run in single query mode
        query = " ".join(sys.argv[1:])
        run_single_query(query)
    else:
        # Run in interactive mode
        run_interactive_mode()


def run_single_query(query: str):
    """
    Run a single query and return the result.
    
    Args:
        query: The user query to process
    """
    print("Processing your query...")
    print(f"Query: {query}")
    print("-" * 50)
    
    try:
        answer = process_query(query)
        print("Answer:")
        print(answer)
    except Exception as e:
        print(f"Error processing query: {e}")


def run_interactive_mode():
    """Run the application in interactive mode."""
    
    print("Welcome to the Agentic RAG System!")
    print("Ask me anything about products, support, or orders.")
    print("Type 'quit', 'exit', or 'q' to end the session.")
    print("-" * 50)
    
    while True:
        try:
            # Get user input
            query = input("\nYour question: ").strip()
            
            # Check for exit commands
            if query.lower() in ['quit', 'exit', 'q', '']:
                print("Goodbye!")
                break
            
            # Process the query
            print("\nProcessing your query...")
            answer = process_query(query)
            
            print("\nAnswer:")
            print(answer)
            print("-" * 50)
            
        except KeyboardInterrupt:
            print("\n\nGoodbye!")
            break
        except EOFError:
            print("\n\nGoodbye!")
            break
        except Exception as e:
            print(f"\nError: {e}")
            print("Please try again with a different question.")


def run_query(query: str) -> str:
    """
    Programmatic interface to run a query.
    
    Args:
        query: The user query to process
        
    Returns:
        The response from the RAG system
    """
    # Load environment variables if not already loaded
    load_dotenv()
    
    try:
        return process_query(query)
    except Exception as e:
        return f"Error processing query: {str(e)}"


def get_system_info():
    """Get information about the current system configuration."""
    
    load_dotenv()
    
    info = {
        "google_api_key_configured": bool(os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")),
        "embedding_model": os.getenv("EMBEDDING_MODEL", "mixedbread-ai/mxbai-embed-large-v1"),
        "llm_model": os.getenv("LLM_MODEL", "gemini/gemini-2.5-flash"),
        "chroma_db_path": os.getenv("CHROMA_DB_PATH", "chroma_multi_store"),
    }
    
    return info


def display_help():
    """Display help information."""
    
    help_text = """
Agentic RAG System - Help

USAGE:
    python main.py [query]          # Run a single query
    python main.py                  # Run in interactive mode

EXAMPLES:
    python main.py "What products do you have?"
    python main.py "How do I return an item?"
    python main.py "What's the status of order 12345?"

FEATURES:
    - Product catalog search
    - Support knowledge base search  
    - Order information lookup
    - Natural language responses
    - Multi-turn conversations (interactive mode)

CONFIGURATION:
    Make sure your .env file contains:
    - GOOGLE_API_KEY=your_gemini_api_key

COMMANDS (Interactive Mode):
    quit, exit, q    # Exit the application
    help, ?          # Show this help

For more information, see README.md
"""
    print(help_text)


if __name__ == "__main__":
    # Check for help flag
    if len(sys.argv) > 1 and sys.argv[1].lower() in ['--help', '-h', 'help', '?']:
        display_help()
        sys.exit(0)
    
    # Check for info flag
    if len(sys.argv) > 1 and sys.argv[1].lower() in ['--info', '-i', 'info']:
        info = get_system_info()
        print("System Configuration:")
        for key, value in info.items():
            print(f"  {key}: {value}")
        sys.exit(0)
    
    # Run the main application
    main()