from agent.tools import web_search

print("Testing Web Search Tool")
print("=" * 50)

result = web_search.invoke({
    "query": "Latest developments in Python programming language"
})

print(result)