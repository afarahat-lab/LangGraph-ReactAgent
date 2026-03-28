from dotenv import load_dotenv
from uuid_utils import uuid4

load_dotenv()

from langgraph.graph import StateGraph, END
from typing import TypedDict, Annotated
from langchain_core.messages import AnyMessage, SystemMessage, HumanMessage, ToolMessage
from langchain_openai import ChatOpenAI
from langchain_tavily import TavilySearch
from langgraph.checkpoint.sqlite import SqliteSaver
from uuid import uuid4

def reduce_messages(left: list[AnyMessage], right: list[AnyMessage]) -> list[AnyMessage]:
    # assign ids to messages that don't have them
    for message in right:
        if not message.id:
            message.id = str(uuid4())
    # merge the new messages with the existing messages
    merged = left.copy()
    for message in right:
        for i, existing in enumerate(merged):
            # replace any existing messages with the same id
            if existing.id == message.id:
                merged[i] = message
                break
        else:
            # append any new messages to the end
            merged.append(message)
    return merged

class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], reduce_messages]

class Agent:
    def __init__(self, model, tools, checkpointer, system=""):
        self.system = system
        graph = StateGraph(AgentState)
        graph.add_node("llm", self.call_openai)
        graph.add_node("action", self.take_action)
        graph.add_conditional_edges(
            "llm", self.exists_action, {True: "action", False: END}
        )
        graph.add_edge("action", "llm")
        graph.set_entry_point("llm")
        self.graph = graph.compile(
            checkpointer=checkpointer,
            interrupt_before=["action"]
        )
        self.tools = {t.name: t for t in tools}
        self.model = model.bind_tools(tools)

    def exists_action(self, state: AgentState):
        result = state["messages"][-1]
        return len(result.tool_calls) > 0

    def call_openai(self, state: AgentState):
        messages = state["messages"]
        if self.system:
            messages = [SystemMessage(content=self.system)] + messages
        message = self.model.invoke(messages)
        return {"messages": [message]}

    def take_action(self, state: AgentState):
        tool_calls = state["messages"][-1].tool_calls
        results = []
        for t in tool_calls:
            print(f"Calling: {t}")
            if not t["name"] in self.tools:  # check for bad tool name from LLM
                print("\n ....bad tool name....")
                result = "bad tool name, retry"  # instruct LLM to retry if bad
            else:
                result = self.tools[t["name"]].invoke(t["args"])
            results.append(
                ToolMessage(tool_call_id=t["id"], name=t["name"], content=str(result))
            )
        print("Back to the model!")
        return {"messages": results}


with SqliteSaver.from_conn_string(":memory:") as memory:
    tool = TavilySearch(max_results=4)  # increased number of results

    from langchain_core.messages import (
        AnyMessage,
        SystemMessage,
        HumanMessage,
        AIMessage,
    )

    prompt = """You are a smart research assistant. Use the search engine to look up information. \
    You are allowed to make multiple calls (either together or in sequence). \
    Only look up information when you are sure of what you want. \
    If you need to look up some information before asking a follow up question, you are allowed to do that!
    """
    model = ChatOpenAI(model="gpt-3.5-turbo")  # reduce inference cost
    abot = Agent(model, [tool], checkpointer=memory, system=prompt)
    thread = {"configurable": {"thread_id": "1"}}

    # query = "Who won the super bowl in 2024? In what state is the winning team headquarters located? \
    # What is the GDP of that state? Answer each question."
    # query= "What is the weather in sf?"
    query = "What is the weather in LA?"

    messages = [HumanMessage(content=query)]

    for event in abot.graph.stream({"messages": messages}, thread):
        for v in event.values():
            print(v)

    # Now, let's say we want to modify the tool calls made by the LLM before they are executed.
    # We can do that by modifying the state in between the "llm" and "action" nodes, since we set
    #  `interrupt_before=["action"]` in the graph compiler.
    current_values = abot.graph.get_state(thread)
    print("Current tool calls:", current_values.values['messages'][-1].tool_calls)
    # Change the tool call arguments to search for weather in Louisiana instead of LA
    _id = current_values.values['messages'][-1].tool_calls[0]['id']
    current_values.values['messages'][-1].tool_calls = [
        {'name': 'tavily_search',
        'args': {'query': 'current weather in Louisiana'},
        'id': _id}
    ]
    # Update the graph state with the modified tool calls
    abot.graph.update_state(thread, current_values.values)
    # Print the modified tool calls to verify the change
    modified_values = abot.graph.get_state(thread)
    print("Modified tool calls:", modified_values.values['messages'][-1].tool_calls)

    # Continue streaming the graph execution to see the effect of the modified tool calls
    for event in abot.graph.stream(None, thread):
        for v in event.values():
            print(v)