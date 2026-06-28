from dotenv import load_dotenv, find_dotenv
import os
os.environ["CREWAI_TESTING"] = "true"
os.environ["MODEL"] = "gpt-4o-mini"

_ = load_dotenv(find_dotenv())

from openai import OpenAI
from openai.types.responses import WebSearchToolParam
from crewai.tools import BaseTool
import os

client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])


class OpenAIWebSearchTool(BaseTool):
    name: str = "OpenAI Web Search"
    description: str = "Search the web using OpenAI."

    def _run(self, query: str) -> str:
        web_search_tool: WebSearchToolParam = {
            "type": "web_search"
        }

        response = client.responses.create(
            model="gpt-4.1-mini",
            tools=[web_search_tool],
            input=query,
        )

        return response.output_text

