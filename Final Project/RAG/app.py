
import streamlit as st
from agent.agent import run_agent


# --------------------------------------------------
# Page configuration
# --------------------------------------------------

st.set_page_config(
    page_title="Intelligent Software Assistant",
    page_icon="🤖",
    layout="wide"
)

# --------------------------------------------------
# Application header
# --------------------------------------------------

st.title("🤖 Intelligent Software Engineering Assistant")

st.markdown(
    """
    Welcome! I am an AI assistant designed to help with
    software engineering and programming questions.

    I can use three tools:
    - **RAG Search:** Search the internal software engineering knowledge base.
    - **Calculator:** Perform mathematical calculations.
    - **Web Search:** Find recent information on the web.
    """
)

st.divider()


# --------------------------------------------------
# Session state
# --------------------------------------------------

if "messages" not in st.session_state:
    st.session_state.messages = []


# --------------------------------------------------
# Helper functions
# --------------------------------------------------

def extract_agent_information(result):
    """
    Extract the final answer and tool execution trace
    from the agent result.
    """

    messages = result.get("messages", [])

    final_answer = ""
    tool_calls = []
    tool_results = []

    for message in messages:

        # Extract tool calls
        message_tool_calls = getattr(message, "tool_calls", None)

        if message_tool_calls:
            for tool_call in message_tool_calls:
                tool_calls.append({
                    "name": tool_call.get("name", "Unknown"),
                    "arguments": tool_call.get("args", {})
                })

        # Extract tool outputs
        if getattr(message, "type", None) == "tool":
            tool_results.append({
                "name": getattr(message, "name", "Unknown"),
                "output": str(message.content)
            })

    # The last message normally contains the final answer
    if messages:
        final_answer = str(messages[-1].content)

    return final_answer, tool_calls, tool_results


# --------------------------------------------------
# Sidebar
# --------------------------------------------------

with st.sidebar:
    st.header("About this project")

    st.write(
        """
        This application combines Retrieval-Augmented Generation
        (RAG) with an AI Agent.

        **Available tools:**
        """
    )

    st.markdown(
        """
        - 📚 RAG Search
        - 🧮 Calculator
        - 🌐 Web Search
        """
    )

    st.divider()

    st.caption("Intelligent Software Engineering Assistant")

    if st.button("Clear conversation", use_container_width=True):
        st.session_state.messages = []
        st.rerun()


# --------------------------------------------------
# Display conversation history
# --------------------------------------------------

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

        # Display tool execution trace for assistant messages
        if message["role"] == "assistant" and message.get("tool_calls"):

            with st.expander("View tool execution details"):

                st.markdown("**Tools invoked by the agent**")

                for index, tool_call in enumerate(message["tool_calls"], 1):
                    st.write(f"{index}. {tool_call['name']}")
                    st.json(tool_call["arguments"])

                st.markdown("**Tool outputs**")

                for tool_result in message["tool_results"]:
                    with st.expander(
                        f"Output: {tool_result['name']}"
                    ):
                        st.markdown(tool_result["output"])


# --------------------------------------------------
# Chat input and agent execution
# --------------------------------------------------

user_question = st.chat_input(
    "Ask me a software engineering question..."
)

if user_question:

    # Display user question
    st.session_state.messages.append({
        "role": "user",
        "content": user_question
    })

    with st.chat_message("user"):
        st.markdown(user_question)

    # Execute AI Agent
    with st.chat_message("assistant"):

        with st.spinner("The AI agent is processing your question..."):

            try:
                result = run_agent(user_question)

                answer, tool_calls, tool_results = (
                    extract_agent_information(result)
                )

                st.markdown(answer)

                # Display execution trace
                if tool_calls:

                    with st.expander("View tool execution details"):

                        st.markdown("**Tools invoked by the agent**")

                        for index, tool_call in enumerate(tool_calls, 1):
                            st.write(f"{index}. {tool_call['name']}")
                            st.json(tool_call["arguments"])

                        st.markdown("**Tool outputs**")

                        for tool_result in tool_results:
                            with st.expander(
                                f"Output: {tool_result['name']}"
                            ):
                                st.markdown(tool_result["output"])

                else:
                    st.info("No tools were invoked for this question.")

                # Save assistant response
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "tool_calls": tool_calls,
                    "tool_results": tool_results
                })

            except Exception as error:
                error_message = (
                    f"An error occurred while processing your question: {error}"
                )

                st.error(error_message)

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": error_message,
                    "tool_calls": [],
                    "tool_results": []
                })
