"""Tests for the MCP server. They connect to it like an app would, with no internet and no model."""
import asyncio

import requests
from mcp import Client

from src.agent import tools
from src.agent.mcp_server import server


def talk(action):
    """Connect to the server, do one thing and disconnect."""
    async def run():
        async with Client(server) as client:
            return await action(client)
    return asyncio.run(run())


def test_shares_only_the_two_read_only_tools():
    shared = talk(lambda client: client.list_tools()).tools
    assert {tool.name for tool in shared} == {"search_pubmed", "extract_ades"}
    assert all(tool.annotations.read_only_hint and tool.description for tool in shared)


def test_a_search_goes_through_the_server(monkeypatch):
    paper = {"pmid": "1", "title": "Metformin rash.", "abstract": ""}
    monkeypatch.setattr(tools, "get_papers", lambda query, n: ([paper], []))
    result = talk(lambda client: client.call_tool("search_pubmed", {"query": "metformin"}))
    assert not result.is_error
    assert "Metformin rash." in result.content[0].text


def test_a_failed_search_is_an_error_not_an_empty_result(monkeypatch):
    def no_internet(query, n):
        raise requests.ConnectionError("no internet")
    monkeypatch.setattr(tools, "get_papers", no_internet)
    result = talk(lambda client: client.call_tool("search_pubmed", {"query": "metformin"}))
    assert result.is_error
