"""Chat history: save every chat in SQLite, so it can be continued later, even after the program closes.

    python -m src.agent.chat metformin-1 "What are the side effects of metformin?"
    python -m src.agent.chat metformin-1 "Can it cause headaches?"         # the same ID continues that chat
    python -m src.agent.chat                                              # lists the saved chats
"""
import sqlite3
import sys
from pathlib import Path

from langchain_core.messages import HumanMessage
from langgraph.checkpoint.sqlite import SqliteSaver

from src.agent.graph import builder

CHATS = Path(__file__).parents[2] / "data" / "chats" / "chats.sqlite"      # all chats are in this one file


# Piece 1: the same graph as before, but it saves its state after every step
def chat_agent(file=CHATS):
    file.parent.mkdir(parents=True, exist_ok=True)
    database = sqlite3.connect(file, check_same_thread=False)       # LangGraph may use it from another thread
    return builder.compile(checkpointer=SqliteSaver(database))


def ask(agent, thread_id, question):
    """Ask a question in one chat. LangGraph loads that chat's old messages first, if there are any."""
    # steps and fixes start at 0 for every question, but messages are added to the old ones
    state = agent.invoke({"messages": [HumanMessage(question)], "steps": 0, "fixes": 0},
                         {"configurable": {"thread_id": thread_id}})
    return state["messages"][-1].text


# Piece 2: list the saved chats, so there is no need to remember the IDs
'''
How it works: list_chats() in chat.py gets every thread_id from the SQLite file, then loads each chat and
shows its first question. The most recently used chat comes first.
'''
def list_chats(agent):
    """Every chat's ID with its first question, the most recently used chat first."""
    agent.checkpointer.setup()      # creates the empty tables if nothing was saved yet
    # one chat has many saved states, so group them by chat; newer states have larger IDs
    rows = agent.checkpointer.conn.execute(
        "SELECT thread_id FROM checkpoints GROUP BY thread_id ORDER BY MAX(checkpoint_id) DESC").fetchall()
    chats = {}
    for (thread_id,) in rows:
        state = agent.get_state({"configurable": {"thread_id": thread_id}}).values
        chats[thread_id] = state["messages"][0].text
    return chats


if __name__ == "__main__":
    if len(sys.argv) == 3:
        print(ask(chat_agent(), sys.argv[1], sys.argv[2]))
    elif len(sys.argv) == 1:
        for thread_id, question in list_chats(chat_agent()).items():
            print(f"{thread_id}: {question}")
    else:
        print('To ask, give a chat ID and a question: python -m src.agent.chat metformin-1 "your question"')
