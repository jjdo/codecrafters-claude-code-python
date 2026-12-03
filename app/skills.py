import os
import re
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from glob import iglob
from typing import Literal

import yaml

# Skills ----------------------------------------------------------------------


def find_skills(pat: str = "*") -> Iterator[str]:
    return iglob(f".claude/skills/{pat}/SKILL.md")


# Advertises each SKILL.md file found by find_skills().
#
# Returns a string
#
# """
# - <skill name>: <skill description>
# - <skill name>: <skill description>
# - ...
# """
#
# Raises exception if skill path is invalid or YAML cannot be parsed.
def advertise_skills() -> str:
    def skill_line(skill: str) -> str:
        with open(skill, "r") as f:
            d = yaml.SafeLoader(f).get_data()
        return "- {}: {}".format(d["name"], d["description"])

    return "\n".join(skill_line(skill) for skill in find_skills())


@dataclass
class Skill:
    path: str  # Path to SKILL.md file, not including the file name
    name: str
    description: str
    body: str
    context: Literal["fork"] | None = None

    def as_prompt(self):
        return (
            f"Skill: {self.name} (located at {self.path})\nPaths in the instructions below are relative to that folder.\n\n{self.body}"
            if "scripts/" in self.body
            else self.body
        )


# Loads a SKILL.md file.
#
# Returns a pair (path, skill) or None if the SKILL.md file is not found.
#
# - path is the path (realtve to the project root) of the skill directory.
# - skill is a Skill object.
def load_skill(name: str, args: Iterable[str]) -> Skill | None:
    if skill_path := next(find_skills(name), None):
        with open(skill_path, "r") as f:
            lines = f.readlines()
            if lines and lines[0] == "---\n":
                end = lines.index("---\n", 1)  # closing frontmatter delimiter
                # Load frontmatter as dict
                frontmatter = yaml.SafeLoader("".join(lines[1:end]).strip()).get_data()
                # Load body
                body = "".join(lines[end + 1 :]).strip()
                # Replace placeholders if any
                n_args, body = replace_placeholders(body)
                # Make sure args contains enough replacement values.
                if len(args) < n_args:
                    args = tuple(args) + ("",) * (n_args - len(args))
                return Skill(
                    path=os.path.dirname(skill_path),
                    body=body.format(*args, args=" ".join(args)),
                    **frontmatter,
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
