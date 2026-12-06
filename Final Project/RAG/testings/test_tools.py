from agent.tools import tools

print("Available AI Agent Tools:")
print("=" * 40)

for tool in tools:
    print(f"Name: {tool.name}")
    print(f"Description: {tool.description}")
    print("-" * 40)
