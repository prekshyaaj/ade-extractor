"""Share the agent's two tools over MCP, so other apps such as Claude Code can use them.

Claude Code starts this file by itself. The app brings its own LLM, so Gemini and graph.py are not used here.
"""
from mcp.server import MCPServer
from mcp.types import ToolAnnotations

from src.agent.extract import extract_ades
from src.agent.tools import search_pubmed

server = MCPServer("drug-safety", instructions=(
    "Finds side effects of medicines in PubMed papers. First use search_pubmed, then give extract_ades the papers "
    "that fit best. Give the PMID for each side effect. This is a research demo, not medical advice."))

READ_ONLY = ToolAnnotations(read_only_hint=True)    # tells the app that these tools only look things up

# the same functions the agent uses: MCP reads the name, inputs and description from each one
server.add_tool(search_pubmed, annotations=READ_ONLY)
server.add_tool(extract_ades, annotations=READ_ONLY)


if __name__ == "__main__":
    server.run()        # stdio: the app starts this program and they talk through its input and output
