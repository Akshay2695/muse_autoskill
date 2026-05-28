# Writing Skills

A skill is a self-contained directory that packages a reusable capability: documentation, an optional Python implementation, and optional tests. The agent discovers skills via their `SKILL.md`, loads them on demand with `read_skill`, and can create them automatically via `skill_create`.

---

## Anatomy of a skill package

```
my-skill/
├── SKILL.md              ← required: documentation + frontmatter
├── scripts/
│   └── main.py           ← optional: executable implementation
├── tests/
│   └── test_skill.py     ← optional: pytest tests (required for code skills)
└── resources/            ← optional: data files, templates, etc.
```

The directory name **must exactly match** the `name` field in `SKILL.md`.

---

## SKILL.md format

```markdown
---
name: my-skill
description: One clear paragraph describing what this skill does and when to use it.
version: "1.0.0"
inputs:
  - filepath
  - column_name
outputs:
  - result_dataframe
tags:
  - data
  - pandas
---

# My Skill

## When to use
- When you need to perform X on Y
- When the input is a Z file

## Core principles
1. Always validate input before processing
2. Return structured output, not bare strings
3. Handle missing values explicitly

## Recommended tools and libraries
- `pandas` for data manipulation
- `pathlib.Path` for file paths
- `json` for serialisation

## Workflow
1. Load the input file from `filepath`
2. Validate that `column_name` exists in the DataFrame
3. Perform the computation
4. Return the result as a dict with key `result`
```

### Frontmatter fields

| Field | Required | Description |
|---|---|---|
| `name` | Yes | Kebab-case identifier. Must match directory name. |
| `description` | Yes | One paragraph. This is what the agent reads in the catalog. |
| `version` | No | Semver string, default `"1.0.0"` |
| `inputs` | No | List of parameter names the skill expects |
| `outputs` | No | List of output value names |
| `tags` | No | Free-form tags for discoverability |
| `created_at` | No | ISO timestamp (auto-set by SkillCreator) |
| `updated_at` | No | ISO timestamp (auto-set by SkillRefiner) |

---

## Writing `scripts/main.py`

Keep the script self-contained. Import only from the standard library or packages that are guaranteed available in your sandbox image.

```python
# scripts/main.py
from pathlib import Path
import json


def run(filepath: str, column_name: str) -> dict:
    """
    Load a JSON Lines file and return rows where column_name is non-null.

    Parameters
    ----------
    filepath    : path to the .jsonl file
    column_name : the key to filter on

    Returns
    -------
    dict with key 'result' (list of matching rows)
    """
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {filepath}")

    rows = []
    with path.open() as f:
        for line in f:
            obj = json.loads(line)
            if obj.get(column_name) is not None:
                rows.append(obj)

    return {"result": rows, "count": len(rows)}


if __name__ == "__main__":
    import sys
    result = run(sys.argv[1], sys.argv[2])
    print(json.dumps(result, indent=2))
```

### Rules
- Expose a top-level `run(**kwargs)` function (the agent calls it by name)
- Return a dict, not a bare value — makes results easy to inspect
- Never use `exit()` — the evaluator captures return values
- Avoid hard-coded paths — accept paths as parameters

---

## Writing `tests/test_skill.py`

Tests run inside a Docker container via `pytest`. Write them as standard pytest functions:

```python
# tests/test_skill.py
import sys
import os
import json
import tempfile

# Add scripts/ to sys.path so we can import main
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'scripts'))
from main import run


def test_filters_non_null_column():
    with tempfile.NamedTemporaryFile(mode='w', suffix='.jsonl', delete=False) as f:
        f.write(json.dumps({"id": 1, "value": "hello"}) + "\n")
        f.write(json.dumps({"id": 2, "value": None}) + "\n")
        f.write(json.dumps({"id": 3, "value": "world"}) + "\n")
        fname = f.name

    result = run(filepath=fname, column_name="value")
    assert result["count"] == 2
    assert result["result"][0]["id"] == 1
    assert result["result"][1]["id"] == 3


def test_raises_on_missing_file():
    import pytest
    with pytest.raises(FileNotFoundError):
        run(filepath="/nonexistent.jsonl", column_name="x")
```

### Rules
- Always add `scripts/` to `sys.path` at the top
- One test function per logical behaviour
- Cover the happy path and at least one error path
- Tests must be runnable with `pytest tests/ -v` from the skill root
- Do not require network access inside tests

---

## Doc-only skills (no code)

For skills that document a process, workflow, or API contract without executable code:

```
my-process-skill/
└── SKILL.md    ← only this file
```

Set `needs_code: false` (or simply omit `scripts/` and `tests/`) when calling `skill_create`. The evaluator will register the skill immediately without Docker.

Example:

```markdown
---
name: git-commit-workflow
description: Standard workflow for creating clean, atomic git commits.
---

# Git Commit Workflow

## When to use
- When you need to commit changes to a repository

## Core principles
1. Each commit should be atomic (one logical change)
2. Write the commit message in imperative mood: "Add feature" not "Added feature"

## Workflow
1. `git status` — review staged and unstaged changes
2. `git add -p` — stage changes interactively
3. `git diff --cached` — review what will be committed
4. `git commit -m "<type>(<scope>): <subject>"`
5. `git log --oneline -5` — verify the commit looks correct
```

---

## Registering a hand-written skill

```python
from pathlib import Path
from skills.skill_bank import SkillBank

bank = SkillBank()
pkg = bank.register_from_dir(Path("my-skill"))
print(f"Registered: {pkg.name}")
```

Or from within an agent run:

```bash
python -m muse_autoskill \
  "Register the skill in the directory /tmp/my-skill into the skill bank"
```

---

## Skill lifecycle

```
[created] ──▶ [registered] ──▶ [in-use]
                    │                │
                    │                ▼ record_failure()
                    │           [degraded] (failures >= 3)
                    │                │
                    │                ▼ SkillRefiner.refine()
                    │           [refined] ──▶ reset_failure() → [registered]
                    │                │
                    │                └─ all retries failed → stays [degraded]
                    │                    ↓
                    └──────────────[pruned]  (0 uses, failures >= threshold)
```

---

## Best practices

- **Name skills for capability, not implementation:** `parse-csv` not `run-pandas-read-csv`
- **Keep descriptions precise:** the agent uses description cosine similarity to detect duplicates — vague descriptions cause false merges
- **One capability per skill:** avoid kitchen-sink skills; smaller is easier to test and refine
- **Document edge cases in the Workflow section:** the agent reads this before calling the skill
- **Pin dependency versions in tests:** `import pandas as pd; assert pd.__version__.startswith("2")` prevents silent breakage
