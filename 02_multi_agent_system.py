from dotenv import load_dotenv, find_dotenv
import os
os.environ["CREWAI_TESTING"] = "true"
os.environ["MODEL"] = "gpt-4o-mini"

_ = load_dotenv(find_dotenv())

from crewai import Task, Agent, Crew
from crewai_tools import EXASearchTool, ScrapeWebsiteTool

#--------------------------------------------------------------------------

#from utils import get_exa_api_key

# set the exa API key
#os.environ["EXA_API_KEY"] = get_exa_api_key()

# Create the EXASearchTool instance
#exa_search_tool = EXASearchTool(base_url=os.getenv("EXA_BASE_URL"))


#--------------------------------------------------------------------------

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


exa_search_tool = OpenAIWebSearchTool()

#--------------------------------------------------------------------------



# Create the ScrapeWebsiteTool instance
scrape_website_tool = ScrapeWebsiteTool()


# define the research planner agent
research_planner = Agent(
    role="Research Planner",
    goal="Analyze queries and break them down into smaller, specific research topics.",
    backstory=(
        "You are a research strategist who excels at breaking down complex questions "
        "into manageable research components. You identify what needs to be researched "
        "and create clear research objectives."
    ),
    verbose=True, # set to True to see detailed agent actions
    max_rpm=150,
    max_iter=15
)

researcher = Agent(
    role="Internet Researcher",
    goal="Research thoroughly all assigned topics",
    ### START CODE HERE ###
    backstory=(
        "you are a silled researcher with experience in online investigation "
        "and data collection. You know how to find reliable sources, extract relevant information "
        "and always verify facts across multiple sources to avoid misinformation or hallucinations. "
        "Youy never invent facts and always trace information to its origin."
    ),
    # add the 2 tool instances you created
    tools=[exa_search_tool, scrape_website_tool],
    ### END CODE HERE ###
    verbose=True,
    max_rpm=150,
    max_iter=15
)

fact_checker = Agent(
    role="Fact Checker",
    goal=(
        "Verify data for accuracy, identify inconsistencies, "
        "and flag potential misinformation"
    ),
    ### START CODE HERE ###
    backstory=(
        "you are a quality assurance specialist with expertise in fact-checking "
        "and identifying misinformation and hallucinations. You cross-refence information "
        "spots incosistencies, and ensure all data meets high accuracy standars. You rigorously "
        "check for hallucinated or invented content and require tat all facts be supported by evidence"
    ),
    tools=[exa_search_tool, scrape_website_tool],
    ### END CODE HERE ###
    verbose=True,
    max_rpm=150,
    max_iter=15
)

report_writer = Agent(
    role="Report Writer",
    goal="Write clear, concise, and well-structured reports based on gathered information",
    ### START CODE HERE ###
    backstory=(
        "You are an expert writer who specializes in creating clear, well-structured "
        "research reports. You synthesize complex information into reldable formats and "
        "always include proper citations and sources"
    ),
    ### END CODE HERE ###
    verbose=True,max_rpm=150,
    max_iter=15
)


create_research_plan_task = Task(
    description=(
        "Based on the user's query, break it down into specific topics and key questions, "
        "and create a focused research plan."
        "The user's query is: {user_query}"
    ),
    expected_output=(
        "A research plan with main research topics to investigate, "
        "key questions for each topic, and success criteria for the research."
    ),
    agent=research_planner,
)

# define the gather research data task
gather_research_data_task = Task(
    description=(
        "Using the research plan, collect information on all identified topics. "
        "Cite all sources used."
    ),
    ### START CODE HERE ###
    expected_output=(
        "Comprehensive research data including: information for each"
        "research topic, and citations used along with source credibility notes"
    ),
    agent=researcher
    ### END CODE HERE ###
)

#define the verify information quality task
verify_information_quality_task = Task(
    description=(
        "Review all collected research. Identify any conflicting information, "
        "potential misinformation, or gaps that need addressing."
    ),
    ### START CODE HERE ###
    expected_output=(
        "A report with all the original data you got plus any verified acts vs questionable information, "
        "make sure this is as comprehensive as possible for final report generation "
    ),
    agent=fact_checker
    ### END CODE HERE ###
)

# define the write final report task
write_final_report_task = Task(
    description=(
        "Create a comprehensive report that answers the original query using all verified research data. "
        "Structure it with clear sections, include citations, and provide actionable insights."
    ),
    ### START CODE HERE ###
    expected_output=(
        "A final reseach report containing: executive summary, detailed findings that answer "
        "the user query, supporting evidence and analysis, complete source citations"
    ),
    agent=report_writer
    ### END CODE HERE ###
)

crew = Crew (
    agents = [researcher, research_planner, report_writer, fact_checker],
    tasks = [create_research_plan_task, gather_research_data_task, verify_information_quality_task, write_final_report_task]
)

user_query = "Evaluate the top five emerging AI tools for automating competitive market analysis"

result = crew.kickoff(
    inputs={
        "user_query": user_query,
    }
)

from IPython.display import Markdown
Markdown(result.raw)