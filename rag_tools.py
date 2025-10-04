"""
RAG tools for CrewAI agents.
Provides search functionality across different knowledge bases.
"""

import json
from typing import Dict, List, Any
from crewai.tools import tool
from vector_store import get_vector_store_manager


@tool
def search_catalog(query: str) -> str:
    """
    Search the product catalog for products and their details. 
    Use this when users ask about products, prices, or product availability.
    
    Args:
        query: Search query
        
    Returns:
        JSON string containing search results
    """
    try:
        # Parse query if it's JSON
        if query.strip().startswith('{'):
            query_data = json.loads(query)
            actual_query = query_data.get('query', query)
        else:
            actual_query = query
        
        manager = get_vector_store_manager()
        results = manager.search_collection("catalog", actual_query, n_results=3)
        
        # Format results
        formatted_results = []
        if results.get('documents') and len(results['documents']) > 0:
            documents = results['documents'][0]  # First query results
            formatted_results = documents
        
        return json.dumps({"results": formatted_results})
        
    except Exception as e:
        return json.dumps({"error": f"Error searching catalog: {str(e)}", "results": []})


@tool
def search_support(query: str) -> str:
    """
    Search the support knowledge base for answers to customer support questions. 
    Use this when users ask about policies, procedures, or how-to questions.
    
    Args:
        query: Search query
        
    Returns:
        JSON string containing search results
    """
    try:
        # Parse query if it's JSON
        if query.strip().startswith('{'):
            query_data = json.loads(query)
            actual_query = query_data.get('query', query)
        else:
            actual_query = query
        
        manager = get_vector_store_manager()
        results = manager.search_collection("support_kb", actual_query, n_results=3)
        
        # Format results
        formatted_results = []
        if results.get('documents') and len(results['documents']) > 0:
            documents = results['documents'][0]  # First query results
            formatted_results = documents
        
        return json.dumps({"results": formatted_results})
        
    except Exception as e:
        return json.dumps({"error": f"Error searching support KB: {str(e)}", "results": []})


@tool
def search_orders(query: str) -> str:
    """
    Search order information by customer name, order ID, or product. 
    Use this when users ask about their orders, order status, or order history.
    
    Args:
        query: Search query
        
    Returns:
        JSON string containing search results
    """
    try:
        # Parse query if it's JSON
        if query.strip().startswith('{'):
            query_data = json.loads(query)
            actual_query = query_data.get('query', query)
        else:
            actual_query = query
        
        manager = get_vector_store_manager()
        results = manager.search_collection("orders", actual_query, n_results=3)
        
        # Format results
        formatted_results = []
        if results.get('documents') and len(results['documents']) > 0:
            documents = results['documents'][0]  # First query results
            formatted_results = documents
        
        return json.dumps({"results": formatted_results})
        
    except Exception as e:
        return json.dumps({"error": f"Error searching orders: {str(e)}", "results": []})


@tool
def search_profit_statement(query: str) -> str:
    """
    Search the profit statement for financial data, profit trends, expenses, and hot selling products. 
    Use this when users ask about profits, expenses, financial performance, or best-selling products.
    
    Args:
        query: Search query
        
    Returns:
        JSON string containing search results
    """
    try:
        # Parse query if it's JSON
        if query.strip().startswith('{'):
            query_data = json.loads(query)
            actual_query = query_data.get('query', query)
        else:
            actual_query = query
        
        manager = get_vector_store_manager()
        results = manager.search_collection("profit_statement", actual_query, n_results=3)
        
        # Format results
        formatted_results = []
        if results.get('documents') and len(results['documents']) > 0:
            documents = results['documents'][0]  # First query results
            formatted_results = documents
        
        return json.dumps({"results": formatted_results})
        
    except Exception as e:
        return json.dumps({"error": f"Error searching profit statement: {str(e)}", "results": []})


def get_all_tools():
    """
    Get all available RAG tools.
    
    Returns:
        List of all RAG tool functions
    """
    return [search_catalog, search_support, search_orders, search_profit_statement]


def get_tool_by_name(tool_name: str):
    """
    Get a specific tool by name.
    
    Args:
        tool_name: Name of the tool
        
    Returns:
        The requested tool function
        
    Raises:
        ValueError: If tool name is not found
    """
    tools_map = {
        "search_catalog": search_catalog,
        "search_support": search_support,
        "search_orders": search_orders,
        "search_profit_statement": search_profit_statement
    }
    
    if tool_name not in tools_map:
        raise ValueError(f"Tool '{tool_name}' not found. Available tools: {list(tools_map.keys())}")
    
    return tools_map[tool_name]