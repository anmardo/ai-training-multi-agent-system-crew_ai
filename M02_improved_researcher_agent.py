from dotenv import load_dotenv, find_dotenv
_ = load_dotenv(find_dotenv())

from crewai import Agent, Task, Crew
from crewai_tools import ScrapeWebsiteTool
import os
os.environ["CREWAI_TESTING"] = "true"
from IPython.display import Markdown
import yaml

from utils import OpenAIWebSearchTool

exa_search_tool = OpenAIWebSearchTool()
scrape_website_tool = ScrapeWebsiteTool()

# load the configuration file for the agents
with open('config/agents.yaml', 'r') as file:
    agent_config = yaml.safe_load(file)

# create the agents using the configuration
agent_researcher_planner = Agent(
    config=agent_config['research_planner'],
    verbose=True,
    max_rpm=150,
    max_iter=15
)
agent_internet_researcher = Agent(
    config=agent_config['internet_researcher'],
    tools=[exa_search_tool, scrape_website_tool],
    verbose=True,
    max_rpm=150,
    max_iter=15
)
agent_fact_checker = Agent(
    config=agent_config['fact_checker'],
    tools=[exa_search_tool, scrape_website_tool],
    verbose=True,
    max_rpm=150,
    max_iter=15
)
agent_report_writer = Agent(
    config=agent_config['report_writer'],
    verbose=True,
    max_rpm=150,
    max_iter=15
)



import re

# write the custom guardrail function
def write_report_guardrail(output):
    # get the raw output from the TaskOutput object
    try:
        output = output if type(output)==str else output.raw
    except Exception as e:
        return (False, ("Error retrieving the `raw` argument: "
                        f"\n{str(e)}\n"
                        )
                )

    # convert the output to lowercase
    output_lower = output.lower()

    # check that the summary section exists
    if not re.search(r'#+.*summary', output_lower):
        return (False,
                "The report must include a Summary section with a header like '## Summary'"
                )

    # check that the insights or recommendations sections exist
    if not re.search(r'#+.*insights|#+.*recommendations', output_lower):
        return (False,
                "The report must include an Insights section with a header like '## Insights'"
                )

    ### START CODE HERE ###


    # check that the citations (or references) section exists
    if not re.search(r'#+.*citations|#+.*references', output_lower):
        return (False,
                "The report must include a citations (or references) section with a header like '## Citations' or '## References"
                )

    ### END CODE HERE ###
    return (True, output)

test_report_pass = """
# Report title

## Executive Summary
This is a summary.

## Insights
These are the insights.

## Citations
1. Citation 1
2. Citation 2
"""

print(write_report_guardrail(test_report_pass))

test_report_fail = """
# Report title

## Executive Summary
This is a summary.
"""

print(write_report_guardrail(test_report_fail))

# load the configuration file for the tasks
with open('config/tasks.yaml', 'r') as file:
    task_config = yaml.safe_load(file)

### START CODE HERE ###

# create the tasks using the configuration
task_create_research_plan = Task(
    config=task_config['create_research_plan'],
    agent=agent_researcher_planner
)

task_gather_research_data = Task(
    config=task_config['gather_research_data'],
    agent=agent_internet_researcher,
)

task_verify_information_quality = Task(
    config=task_config['verify_information_quality'],
    agent=agent_fact_checker,
)

task_write_final_report = Task(
    config=task_config['write_final_report'],
    agent=agent_report_writer,
    guardrails=[write_report_guardrail], # add the custom guardrail
)

### END CODE HERE ###


def save_file_hook(result):
    """
    Save the final research report to a local markdown file
    """
    try:
        # Get the final report content from the last task output
        if hasattr(result, 'tasks_output') and result.tasks_output:
            report_content = result.tasks_output[-1].raw
        else:
            report_content = str(result)

        filename = f"research_report.md"

        # Save to file
        with open(filename, 'w', encoding='utf-8') as f:
            f.write(report_content)

        print(f"Report successfully saved to: {filename}")

    except Exception as e:
        print(f"Error saving report to file: {str(e)}")


# Create the urban planning crew
deep_research_crew = Crew(
    # include all the agents
    agents=[agent_internet_researcher,
            agent_internet_researcher,
            agent_fact_checker,
            agent_report_writer],
    # include all the tasks in the order to be executed
    tasks=[task_create_research_plan,
           task_gather_research_data,
           task_verify_information_quality,
           task_write_final_report],

    ### START CODE HERE ###

    # add memory to the crew
    memory=True,
    # add the after kickoff hook
    after_kickoff_callbacks=[save_file_hook]

    ### END CODE HERE ###
)

inputs = {
    "user_query" : "What is the best programming language for corporate applications?"
}

result = deep_research_crew.kickoff(inputs=inputs)
