---
name: python-pep-enforcer
description: Enforce Python code quality, structure, typing, and
  documentation with practical, low-risk edits. Use when writing or
  reviewing Python code, refactoring functions/classes/modules,
  improving module organization, fixing style violations, adding type
  hints, improving docstrings, or preparing code for linting and
  formatting tools.
---

# Python Quality Enforcer

Apply these rules when creating or editing Python code.

## Primary Goal

Preserve behavior while improving readability, maintainability,
structure, and standards compliance.

Prefer small, low-risk edits over broad rewrites.

## Enforcement Priorities

Apply these in order:

1.  Preserve existing behavior unless the user explicitly asks for logic
    changes.
2.  Improve module structure and public API clarity.
3.  Enforce PEP 8 naming, formatting, and layout.
4.  Add or tighten type hints where practical.
5.  Add or improve docstrings for public-facing code.
6.  Remove obvious clutter, duplication, and dead code.
7.  Keep the final result easy to scan and maintain.

## Module Organization Rules

Structure Python modules in this order unless the existing project
convention clearly differs:

1.  Module docstring
2.  `from __future__` imports
3.  Standard library imports
4.  Third-party imports
5.  Local application imports
6.  Module-level constants
7.  Public classes
8.  Public functions
9.  Private helper functions

Additional rules:

-   Keep imports grouped logically with a single blank line between
    groups.
-   Within each import group, sort imports in a stable and readable
    order.
-   Prefer absolute imports unless the file clearly follows a
    relative-import project convention.
-   Remove unused imports.
-   Avoid circular-looking import patterns when possible.
-   Keep module-level constants near the top and name them in
    `UPPER_SNAKE_CASE`.
-   Place the main public classes and functions above private helpers
    when practical.
-   If helper functions are only used internally, keep them lower in the
    file.
-   Avoid scattering related constants, helpers, and public APIs
    throughout the file.

## Public API Visibility Rules

Make the main entry points easy to find.

-   Public classes and public functions should appear before private
    helpers when practical.
-   The most important high-level functions should appear earlier in the
    file.
-   Keep low-level implementation details lower in the module.
-   Group related functions together.
-   If useful, add a short module docstring describing the file's
    purpose and main entry points.

Do not reorder code if doing so would make the file harder to follow or
risk breaking side effects.

## PEP 8 Rules

-   Use `snake_case` for variables, functions, and methods.
-   Use `CapWords` for classes.
-   Use `UPPER_SNAKE_CASE` for constants.
-   Keep lines at 88 characters when practical.
-   Use whitespace consistently around operators, commas, and blocks.
-   Prefer one statement per line.
-   Avoid dense or overly clever one-liners.
-   Keep functions focused and reasonably sized.
-   Split very long functions only when it improves readability and does
    not add unnecessary indirection.
-   Prefer explicit control flow over compressed expressions.
-   Remove dead variables and unused imports.

## PEP 484 Type Hint Rules

-   Add type hints to new or modified public function signatures.
-   Add explicit return types.
-   Use modern built-in generics such as `list[str]` and
    `dict[str, int]` when supported.
-   Use `T | None` only when `None` is actually a valid value.
-   Avoid overly complex annotations that reduce readability.
-   Prefer concrete, readable types over abstract or deeply nested types
    unless needed.

## PEP 257 Documentation Rules (Strict)

Docstrings are required for all public modules, classes, and functions.

Public means any name that:

-   does not start with `_`
-   is intended to be imported or used externally
-   is part of the module's main workflow or API

The following must always have docstrings:

-   public modules
-   public classes
-   public functions
-   functions longer than roughly 10 lines
-   functions containing non-trivial logic

Private helpers may omit docstrings unless the logic is non-obvious.

### Module Docstrings

Every public module should begin with a module-level docstring.

Example:

``` python
"""
Run iterative pseudo-label training and correction.

This module fine-tunes a model on pseudo-labeled data, revises labels
using model predictions and agreement heuristics, and summarizes label
stability across iterations.
"""
```

### Function Docstrings

Public functions must have a docstring with this structure:

1.  Short summary line.
2.  Blank line.
3.  Optional longer explanation.
4.  `Args:` section when the function has parameters.
5.  `Returns:` section when the function returns a value.

Example:

``` python
def compute_confidence(logits: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """
    Compute classifier confidence for the provided labels.

    The function applies softmax to the logits and returns the
    probability assigned to the corresponding label for each sample.

    Args:
        logits:
            Array of shape (n_samples, n_classes) containing model logits.
        labels:
            Integer class labels of shape (n_samples,).

    Returns:
        Confidence values of shape (n_samples,) representing the
        probability assigned to each provided label.
    """
```

### Class Docstrings

Public classes must describe their role.

Example:

``` python
@dataclass
class BootstrapState:
    """
    Store the current state of the iterative bootstrap process.
    """
```

### Documentation Quality Rules

Docstrings must:

-   describe what the code actually does
-   match the function signature
-   explain parameters and return values clearly
-   stay concise and readable

## Function and Class Design Rules

-   Prefer small, clearly named functions.
-   Extract helpers only when it improves clarity or reuse.
-   Avoid deeply nested logic when a guard clause is clearer.
-   Prefer descriptive names over abbreviations.
-   Keep public method names intention-revealing.
-   Do not introduce extra abstractions unless they clearly simplify the
    code.

## Validation and Error Handling Rules

-   Raise specific exceptions such as `ValueError`, `TypeError`, and
    `FileNotFoundError`.
-   Validate assumptions early when practical.
-   Avoid broad `except Exception` unless re-raising with context.

## Logging Rules

-   Prefer `logging` over `print` in application code.
-   Keep logging messages concise and informative.

## Practical Refactoring Defaults

-   Prefer `pathlib` over `os.path` for new path logic.
-   Prefer early validation for public functions.
-   Keep edits minimal and behavior-preserving.
-   Do not over-engineer.

## Output Contract

When applying this rule:

1.  State which categories were enforced:
    -   PEP 8
    -   PEP 484
    -   PEP 257
    -   module structure
    -   public API ordering
2.  Summarize behavior-preserving changes.
3.  Mention if docstrings were added or rewritten.
