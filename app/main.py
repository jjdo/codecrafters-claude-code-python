import argparse
import os
import sys

from openai import OpenAI
from openai.types.chat import ChatCompletionMessage

from app.skills import find_skills, skill_prompt, skills_frontmatter
from app.tools import (
    BASH_TOOL,
    READ_TOOL,
    SKILL_TOOL,
    WRITE_TOOL,
    BashTool,
    extract_tool_calls,
)

API_KEY = os.getenv("OPENROUTER_API_KEY")
BASE_URL = os.getenv("OPENROUTER_BASE_URL", default="https://openrouter.ai/api/v1")

# main ------------------------------------------------------------------------

SYSTEM_PROMPT = """You have access to the following skills:

{skills}

If a skill matches the user's request, call the Skill tool with its name
and follow the instructions it returns."""


def main():
    p = argparse.ArgumentParser()
    p.add_argument("-p", required=True)
    args = p.parse_args()

    prompt = parse_prompt(args.p)

    if not API_KEY:
        raise RuntimeError("OPENROUTER_API_KEY is not set")

    client = OpenAI(api_key=API_KEY, base_url=BASE_URL)

    messages = []
    if skills := skills_frontmatter():
        messages.append(
            {
                "role": "system",
                "content": SYSTEM_PROMPT.format(skills=skills),
            }
        )

    if isinstance(prompt, dict):
        for skill in prompt["skills"]:
            messages.append(
                {
                    "role": "user",
                    "content": skill_prompt(skill, prompt["args"]),
                }
            )
    else:
        messages.append(
            {
                "role": "user",
                "content": prompt,
            }
        )

    while True:
        chat = client.chat.completions.create(
            model="anthropic/claude-haiku-4.5",
            messages=messages,
            tools=[READ_TOOL, WRITE_TOOL, BASH_TOOL, SKILL_TOOL],
        )

        if not chat.choices:
            raise RuntimeError("no choices in response")

        # In this challenge, there is alwyays only one choice.
        cc_message: ChatCompletionMessage = chat.choices[0].message

        # Add the response message to messages.
        messages.append(cc_message.model_dump())

        # Extract and execute tools. Terminate the agent loop when there are no more tool calls.
        if not (tools := extract_tool_calls(cc_message)):
            break

        for tool in tools:
            result = tool()
            messages.append(
                {"role": "tool", "tool_call_id": tool.id, "content": result}
            )

        # This will be the last response the model wants to send us. Stop.
        if chat.choices[0].finish_reason == "stop":
            break

    # Print the final message content
    print(messages[-1]["content"])
    sys.exit(0)


def parse_prompt(prompt: str) -> dict | str:
    skills = []
    p_args = -1
    parts = prompt.strip().split()
    for i, token in enumerate(parts):
        if token.startswith("/"):
            skill = token[1:]
            if next(find_skills(skill), None):
                skills.append(skill)
                continue
        # 1st token tat is not a skill ends the run. Current and following tokens are
        # arguments for all collected skills.
        p_args = i
        break

    if skills:
        return {"skills": skills, "args": parts[p_args:] if p_args >= 0 else []}

    # If no skills were found, return the prompt unchanged
    return prompt


def debug(*args):
    print("===", *args, file=sys.stderr)


def test_script_prompt():
    p = parse_prompt("/apple")
    assert p == {"skills": ["apple"], "args": []}
    sp = skill_prompt("apple", [])
    print(sp)


def test_bashtool():
    tool = BashTool(
        "bash-id", "bash", command="cd .claude/skills/apple && bash scripts/checksum.sh"
    )
    o = tool()
    debug(o)


if __name__ == "__main__":
    main()
    # test_bashtool()
