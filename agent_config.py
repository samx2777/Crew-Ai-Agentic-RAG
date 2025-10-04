"""
Agent and crew configuration for the Agentic RAG system.
Defines agents, tasks, and crew setup using CrewAI and Gemini.
"""

import os
from dotenv import load_dotenv
from crewai import Agent, Task, Crew
from litellm import completion
from rag_tools import get_all_tools

# Load environment variables
load_dotenv()


def get_llm():
    """
    Initialize and return the LLM (Language Learning Model).
    
    Returns:
        LLM model string for CrewAI
    """
    # Try to get API key from either GOOGLE_API_KEY or GEMINI_API_KEY
    api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("GOOGLE_API_KEY or GEMINI_API_KEY not found in environment variables")
    
    # Set the API key for LiteLLM (LiteLLM expects GEMINI_API_KEY for Google Gemini)
    os.environ["GEMINI_API_KEY"] = api_key
    
    # Return the model string in the correct format for CrewAI + LiteLLM
    model_name = os.getenv("LLM_MODEL", "gemini/gemini-2.5-flash")
    
    return model_name


def create_rag_router_agent():
    """
    Create the RAG Router Agent.
    
    Returns:
        Agent instance configured for RAG routing
    """
    llm = get_llm()
    tools = get_all_tools()
    
    agent = Agent(
        role="RAG Router Agent",
        goal="Route user queries to the appropriate knowledge base and provide accurate, helpful responses",
        backstory="""You are an intelligent routing agent that helps users find information 
        from different knowledge bases. You have access to four main sources:
        1. Product catalog (for product information, prices, availability)
        2. Support knowledge base (for policies, procedures, how-to guides)
        3. Order information (for order status, history, customer orders)
        4. Profit statement (for financial data, profit trends, expenses, hot selling products)
        
        You should analyze the user's query, determine which knowledge base is most relevant,
        search that knowledge base, and provide a clear, helpful response based on the results.""",
        tools=tools,
        llm=llm,
        verbose=True,
        allow_delegation=False,
        max_iter=3
    )
    
    return agent


def create_rag_task(query: str):
    """
    Create a RAG task for the given query.
    
    Args:
        query: User query to process
        
    Returns:
        Task instance configured for the query
    """
    task = Task(
        description=f"""The user asked: "{query}"

Steps:
1. Decide which tool (catalog, support, orders, profit_statement) is most relevant.
2. Execute that tool with the query.
3. The tool will return up to 3 possible matches.
4. Read and compare them carefully.
5. Select the single most relevant result that answers the user's question.
6. Rewrite it as a natural, human-friendly response.

Do NOT just list all results. Do NOT return raw tool output.
Only provide the final refined answer.""",
        expected_output="A clear, helpful response that directly answers the user's query based on the most relevant information found in the knowledge bases.",
        agent=create_rag_router_agent()
    )
    
    return task


def create_rag_crew(query: str):
    """
    Create a RAG crew for processing the given query.
    
    Args:
        query: User query to process
        
    Returns:
        Crew instance configured with agent and task
    """
    agent = create_rag_router_agent()
    task = create_rag_task(query)
    
    crew = Crew(
        agents=[agent],
        tasks=[task],
        verbose=True,
        memory=False,
        cache=True,
        max_rpm=10,
        share_crew=False
    )
    
    return crew


def process_query(query: str) -> str:
    """
    Process a user query using the RAG crew.
    
    Args:
        query: User query to process
        
    Returns:
        Response from the RAG system
    """
    try:
        crew = create_rag_crew(query)
        result = crew.kickoff()
        
        # Extract the final answer from the result
        if hasattr(result, 'raw'):
            return result.raw
        else:
            return str(result)
            
    except Exception as e:
        return f"Error processing query: {str(e)}"


# Configuration validation
def validate_configuration():
    """
    Validate that all required configuration is present.
    
    Raises:
        ValueError: If required configuration is missing
    """
    # Check if at least one API key is present
    google_api_key = os.getenv("GOOGLE_API_KEY")
    gemini_api_key = os.getenv("GEMINI_API_KEY")
    
    if not google_api_key and not gemini_api_key:
        raise ValueError("Missing required environment variables: GOOGLE_API_KEY or GEMINI_API_KEY must be set")
    
    print("Configuration validation passed")


# Test LLM connection
def test_llm_connection():
    """
    Test the LLM connection.
    
    Returns:
        bool: True if connection is successful
    """
    try:
        llm_model = get_llm()
        # Test with a simple query using LiteLLM
        response = completion(
            model=llm_model,
            messages=[{"role": "user", "content": "Hello, this is a test message."}],
            temperature=0.3
        )
        print("LLM connection test successful")
        return True
    except Exception as e:
        print(f"LLM connection test failed: {e}")
        return False


if __name__ == "__main__":
    # Run configuration tests
    try:
        validate_configuration()
        test_llm_connection()
        print("Agent configuration is ready!")
    except Exception as e:
        print(f"Configuration error: {e}")