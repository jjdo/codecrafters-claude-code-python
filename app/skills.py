import os
import re
from collections.abc import Iterable, Iterator
from glob import iglob

import yaml

# Skills ----------------------------------------------------------------------


def find_skills(pat: str = "*") -> Iterator[str]:
    return iglob(f".claude/skills/{pat}/SKILL.md")


# Loads the front matter of each YAML file given in 'skils'.
#
# Returns a string
#
# """
# - <skill name>: <skill description>
# - ...
# """
#
# Raises exception if skill path is invalid or YAML cannot be parsed.
def skills_frontmatter() -> str:
    def skill_line(skill: str) -> str:
        with open(skill, "r") as f:
            d = yaml.SafeLoader(f).get_data()
        return "- {}: {}".format(d["name"], d["description"])

    return "\n".join(skill_line(skill) for skill in find_skills())


# Loads a skill body as a prompt. If the skill references a script
# returns a prompt containing the skill body and able to load and execute
# the script.
def skill_prompt(name: str, args: Iterable[str]) -> str:
    if skill := skill_body(name, args):
        path, body = skill
        return (
            f"Skill: {name} (located at {path})\nPaths in the instructions below are relative to that folder.\n\n{body}"
            if "scripts/" in body
            else body
        )

    return ""


# Returns a pair (path, body) of a SKILL.md file.
#
# - path is the path (realtve to the project root) of the SKILL.md file.
# - body is the skill body text, skipping the YAML frontmatter.
#
# None if the SKILL.md file is not found.
def skill_body(name: str, args: Iterable[str]) -> tuple[str, str] | None:
    if skill_path := next(find_skills(name), None):
        with open(skill_path, "r") as f:
            lines = f.readlines()
            if lines and lines[0] == "---\n":
                end = lines.index("---\n", 1)  # closing frontmatter delimiter
                body = "".join(lines[end + 1 :]).strip()
                # Replace placeholders if any
                n_args, body = replace_placeholders(body)
                # Make sure args contains enough replacement values.
                if len(args) < n_args:
                    args = tuple(args) + ("",) * (n_args - len(args))
                return (
                    os.path.dirname(skill_path),
                    body.format(*args, args=" ".join(args)),
                )

    return None


PLACEHOLDER_RE = re.compile(r"\$ARGUMENTS\[(\d+)\]|\$ARGUMENTS|\$(\d+)")


def replace_placeholders(s: str) -> tuple[int, str]:
    pos_args = set()

    def repl(m: re.Match) -> str:
        nonlocal pos_args
        if m.group(1) is not None:  # $ARGUMENTS[N]
            n = m.group(1)
            pos_args.add(n)
            return f"{{{n}}}"
        if m.group(2) is not None:  # $N
            n = m.group(2)
            pos_args.add(n)
            return f"{{{n}}}"
        return "{args}"  # $ARGUMENTS

    sr = PLACEHOLDER_RE.sub(repl, s)
    return (len(pos_args), sr)
