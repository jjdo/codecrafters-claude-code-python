import os

import pytest

from app.skills import load_skill


# Creates a temporary <tmp_dir>/<name>/SKILL.md with the data given
# by the 'skill" marker and returns its path.
#
# # Usage
#
# @pytest.mark.skill(
#   name="apple",
#   description="a skill",
#   [context=fork],
#   body="The skill body"
# )
# def test_skill(skill_file):
#   assert skill_file == "/tmp/apple/SKILL.md"
#
# # Skill marker arguments
#
# - 'name', 'description' and 'context' form the skill's frontmatter.
# - 'name', 'description' and 'body' are required.
# - 'context' defaults to None.
@pytest.fixture
def skill_file(request, tmp_path):
    if marker := request.node.get_closest_marker("skill"):
        # Required
        assert marker.kwargs.get("name")
        assert marker.kwargs.get("description")
        assert marker.kwargs.get("body")
        skill_path = os.path.join(str(tmp_path), marker.kwargs["name"], "SKILL.md")
        os.makedirs(os.path.dirname(skill_path))
        skill_text = f"---\nname: {marker.kwargs['name']}\ndescription: {marker.kwargs['description']}\n"
        if context := marker.kwargs.get("context"):
            skill_text += f"context: {context}\n"
        skill_text += "---\n"
        skill_text += marker.kwargs.get("body")
        with open(skill_path, "w+", encoding="utf-8") as f:
            f.write(skill_text)
        yield skill_path


@pytest.mark.skill(
    name="apple",
    description="Use this skill when the user asks about the on-call rotation.",
    body="""
Respond with exactly one word: blueberry
""",
)
def test_load_skill(skill_file, monkeypatch):
    monkeypatch.setattr("app.skills.find_skills", lambda _: iter([skill_file]))
    from app.skills import load_skill

    skill = load_skill("apple", [])
    assert skill.path == os.path.dirname(skill_file)
    assert skill.name == "apple"


@pytest.mark.skill(
    name="apple",
    description="Use this skill when the user asks about the on-call rotation.",
    body="""
Run `scripts/$0` using the Bash tool.
""",
)
def test_skill_as_prompt(skill_file, monkeypatch):
    monkeypatch.setattr("app.skills.find_skills", lambda _: iter([skill_file]))

    skill = load_skill("apple", ["checksum.md"])
    prompt = skill.as_prompt()
    assert f"(located at {os.path.dirname(skill_file)})" in prompt
