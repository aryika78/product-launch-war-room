"""
Agents module — each file defines one war room participant.

HOW AN AGENT WORKS:
1. It receives the shared state (the whiteboard)
2. It calls tools to analyze data (real Python functions)
3. It sends the tool results + a prompt to the LLM
4. The LLM reasons about the data and produces a structured report
5. The agent returns its report, which gets added to the state

WHY separate files per agent?
- Clean separation of concerns (each agent has ONE job)
- Easy to add/remove agents without touching other code
- Each agent can have its own tools and prompt
"""
