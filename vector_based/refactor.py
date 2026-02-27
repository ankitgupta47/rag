from ollama import chat

code = open("utils/chunking_ieee.py", "r", encoding="utf-8").read()

prompt = f"""
You are a senior software engineer.

Task: Refactor the code for readability, modularity, and testability.
Constraints:
- Keep behavior identical.
- No new external dependencies.
- Prefer small pure functions.
- Split the code logically in different files if needed.
- Write function docstrings.
- Avoid code repetition.
- Use meaningful variable and function names.
- Ensure the code is well-organized and follows a logical structure.
- Line of code should not exceed 80 characters.
- Add type hints where helpful.
- If you change APIs, provide a migration note.

Output format:
1) Create a refactored version of the code in a new file called `utils/chunking_ieee_refactored.py`.
2) Then a short bullet list of key refactors (max 8 bullets).

Code:
```python
{code}
"""

stream = chat(
model="qwen2.5-coder:7b",
messages=[{"role": "user", "content": prompt}],
stream=True,
options={"temperature": 0.1, "num_ctx": 8192, "num_gpu": 1})

in_thinking = True
content = ''
thinking = ''
for chunk in stream:
  if chunk.message.thinking:
    if not in_thinking:
      in_thinking = True
      print('Thinking:\n', end='', flush=True)
    print(chunk.message.thinking, end='', flush=True)
    # accumulate the partial thinking 
    thinking += chunk.message.thinking
  elif chunk.message.content:
    if in_thinking:
      in_thinking = False
      print('\n\nAnswer:\n', end='', flush=True)
    print(chunk.message.content, end='', flush=True)
    # accumulate the partial content
    content += chunk.message.content