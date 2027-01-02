"""Utility functions for xmux"""

import importlib
import inspect
import os
import sys
from typing import Any


def find_common_prefix(strings: list[str]) -> str:
    """Find the longest common prefix among strings"""
    if not strings:
        return ""

    # Sort to compare only first and last
    first = min(strings)
    last = max(strings)

    limit = min(len(first), len(last))
    mismatch = limit
    for i in range(limit):
        if first[i] != last[i]:
            mismatch = i
            break

    prefix = first[:mismatch]
    # Only use prefix if it ends at a natural boundary
    if prefix and not prefix.endswith(("/", "_", "-")):
        # Find last boundary
        for sep in ("/", "_", "-"):
            if sep in prefix:
                prefix = prefix[: prefix.rfind(sep) + 1]
                break
        else:
            # No natural boundary, don't use prefix
            prefix = ""

    return prefix


def abbreviate_path(path: str, max_length: int = 20) -> str:
    """Abbreviate a path to fit within max_length"""
    if max_length <= 0:
        return ""

    # Common abbreviations
    replacements = {
        "learning_rate": "lr",
        "batch_size": "bs",
        "num_epochs": "ep",
        "model": "m",
        "experiment": "exp",
        "checkpoint": "ckpt",
        "validation": "val",
        "training": "train",
    }

    # Apply replacements
    result = path
    for long_form, short_form in replacements.items():
        result = result.replace(long_form, short_form)

    # If still too long, use more aggressive abbreviation
    if len(result) > max_length:
        parts = result.split("/")
        if len(parts) > 1:
            # Keep last part full, abbreviate others
            abbreviated_parts: list[str] = []
            for part in parts[:-1]:
                if len(part) > 3:
                    # Take first letter of each word/section
                    if "_" in part:
                        abbrev = "".join(word[0] for word in part.split("_"))
                    elif "-" in part:
                        abbrev = "".join(word[0] for word in part.split("-"))
                    else:
                        abbrev = part[:3]
                    abbreviated_parts.append(abbrev)
                else:
                    abbreviated_parts.append(part)

            abbreviated_parts.append(parts[-1])
            result = "/".join(abbreviated_parts)

    # Final truncation if needed
    if len(result) > max_length:
        if max_length <= 3:
            result = result[-max_length:]
        else:
            result = "..." + result[-(max_length - 3) :]

    return result


def generate_unique_names(paths: list[str], max_length: int = 20) -> list[str]:
    """Generate unique abbreviated names for a list of paths"""
    # Find common prefix to remove
    common_prefix = find_common_prefix(paths)
    prefix_len = len(common_prefix)

    # Remove prefix and abbreviate
    names: list[str] = []
    seen_names: set[str] = set()
    next_suffix: dict[str, int] = {}

    for path in paths:
        # Remove common prefix
        if prefix_len and path.startswith(common_prefix):
            shortened = path[prefix_len:]
        else:
            shortened = path

        # Abbreviate
        name = abbreviate_path(shortened, max_length)

        # Ensure uniqueness in O(1) amortized time per duplicate base name
        if name in seen_names:
            counter = next_suffix.get(name, 2)
            candidate = f"{name}-{counter}"
            while candidate in seen_names:
                counter += 1
                candidate = f"{name}-{counter}"
            next_suffix[name] = counter + 1
            name = candidate

        seen_names.add(name)
        names.append(name)

    return names


def smart_window_name(
    log_relpath: str, session_context: list[str] | None = None, max_length: int = 20
) -> str:
    """Generate a smart window name for a single job"""
    if session_context:
        # Use context to find common patterns
        all_paths = session_context + [log_relpath]
        names = generate_unique_names(all_paths, max_length)
        return names[-1]  # Return name for the new path
    else:
        # No context, just abbreviate
        return abbreviate_path(log_relpath, max_length)


def format_status_bar_windows(window_names: list[str], max_width: int = 80) -> str:
    """Format window names for status bar display"""
    # Format: [0:ctrl] [1:name1] [2:name2] ...
    formatted: list[str] = []
    current_width = 0

    for i, name in enumerate(window_names):
        if i == 0:
            item = "[0:ctrl]"
        else:
            # Check if this is a grouped window
            if name.count("-") > 1 and name.split("-")[-1].isdigit():
                # Grouped window, add indicator
                base_name = "-".join(name.split("-")[:-1])
                item = f"[{i}:{base_name}*]"
            else:
                item = f"[{i}:{name}]"

        item_width = len(item) + 1  # +1 for space

        if current_width + item_width > max_width and formatted:
            # Would overflow, stop here
            remaining = len(window_names) - len(formatted)
            formatted.append(f"... +{remaining}")
            break

        formatted.append(item)
        current_width += item_width

    return " ".join(formatted)


class SymbolPath(str):
    module: str
    name: str

    def __new__(cls, module: str, name: str):
        value = f"{module}:{name}"
        obj = super().__new__(cls, value)
        obj.module = module
        obj.name = name
        return obj

    @classmethod
    def from_string(cls, value: str):
        module, name = value.rsplit(":", 1)
        return cls(module, name)

    def __reduce__(self):
        return self.__class__, (self.module, self.name)


def get_symbol_path(cls_or_fn: Any) -> SymbolPath:
    """
    Get the full module path and class name in format 'module.path:ClassName'

    Args:
        cls: The class to serialize

    Returns:
        str: The full path in format 'module.path:ClassName'

    Example:
        >>> class MyClass: pass
        >>> get_class_path(MyClass)
        '__main__:MyClass'

        >>> from collections import defaultdict
        >>> get_class_path(defaultdict)
        'collections:defaultdict'
    """
    module = cls_or_fn.__module__
    class_name = cls_or_fn.__name__

    # If it's in __main__, resolve to actual module path.
    # This happens if one defines classes in the executable.
    if module != "__main__":
        return SymbolPath(module, class_name)

    # Get the file where the function is defined
    file_path = os.path.abspath(inspect.getfile(cls_or_fn))

    # Check for the project root in sys.path (including the empty string case)
    # We have a set of candidates (for example for a file in /a/b/c.py, this could be
    # - a.b.c relative to the project root
    # - b.c relative to module `a` if `a` is in sys.path
    # so just return the shortest candidate match
    relative_candidates = []
    for path_entry in sys.path:
        # Convert empty string to current directory
        actual_path = os.path.abspath(path_entry) if path_entry else os.getcwd()

        # Check if file is strictly within this path (avoid sibling-prefix matches
        # such as /tmp/exp2/mod.py matching /tmp/exp).
        try:
            is_within = os.path.commonpath([actual_path, file_path]) == actual_path
        except ValueError:
            is_within = False
        if is_within:
            # Get relative path from this entry
            rel_path = os.path.relpath(file_path, actual_path)
            # Convert to module path
            module_name = os.path.splitext(rel_path)[0].replace(os.path.sep, ".")
            relative_candidates.append(module_name)

    # Try importing each candidate and check if it matches the file
    # Sort by number of dots to prefer shorter paths (preserves historical behavior)
    # However, skip single-component module names as they're typically not portable
    # across different execution environments (e.g., remote workers)
    for candidate in sorted(relative_candidates, key=lambda x: x.count(".")):
        # Skip single-component names unless no other option exists
        if "." not in candidate and len(relative_candidates) > 1:
            continue
        try:
            mod = importlib.import_module(candidate)
            # Check if the imported module's file matches the original file
            if os.path.samefile(getattr(mod, "__file__", ""), file_path):
                return SymbolPath(candidate, class_name)
        except Exception:
            continue
    raise ValueError(
        f"Could not find valid importable module name for function {cls_or_fn} in {file_path}."
    )
