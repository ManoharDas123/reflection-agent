from typing import TypedDict, Annotated #TypedDict is a structured dictionary, Annoteted will help us add metadata to those TypeHint

from dotenv import load_dotenv
load_dotenv()

from langchain_core.messages import BaseMessage, HumanMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

from chains import generate_chain, reflect_chain

class MessageGraph(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]

REFLECT = "reflect"
GENERATE = "generate"

def generation_node(state: MessageGraph):
    return {"messages": [generate_chain.invoke({"messages": state["messages"]})]}

def reflection_node(state: MessageGraph):
    res = reflect_chain.invoke({"messages": state["messages"]})
    return {"messages": [HumanMessage(content=res.content)]}

builder = StateGraph(state_schema=MessageGraph)
builder.add_node(GENERATE, generation_node)
builder.add_node(REFLECT, reflection_node)
builder.add_edge(REFLECT, GENERATE)

def should_continue(state: MessageGraph):
    if len(state["messages"]) >6:
        return END
    return REFLECT

builder.add_edge(START, GENERATE)
builder.add_conditional_edges(GENERATE, should_continue, path_map={END:END, REFLECT:REFLECT})

graph = builder.compile()
print(graph.get_graph().draw_mermaid())
graph.get_graph().print_ascii()

if __name__=='__main__':
    print('Hello Python')