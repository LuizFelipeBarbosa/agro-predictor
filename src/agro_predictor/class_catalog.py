"""Class metadata shared by classification and labeling workflows."""

import json
import re
from dataclasses import dataclass
from functools import cache
from pathlib import Path

GROUPS: tuple[str, ...] = (
    "crop_rotation",
    "managed_vegetation",
    "natural_cover",
    "water",
    "other",
)

_CATALOG_PATH = Path(__file__).with_name("class_catalog.json")
_COLOR_PATTERN = re.compile(r"^#[0-9a-f]{6}$")
_REQUIRED_STRINGS = ("name", "display", "color", "group", "description")


@dataclass(frozen=True)
class CatalogEntry:
    name: str
    display: str
    color: str
    group: str
    description: str
    requires_temporal_evidence: bool
    human_selectable: bool
    aliases: tuple[str, ...]


@cache
def load_catalog() -> tuple[CatalogEntry, ...]:
    """Load and validate the class catalog while preserving its JSON order."""
    try:
        payload = json.loads(_CATALOG_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"Could not load class catalog {_CATALOG_PATH}: {error}") from error

    if not isinstance(payload, list):
        raise ValueError(  # noqa: TRY004 - catalog validation has one public error type
            "Invalid class catalog:\n- catalog root must be a JSON array"
        )

    problems: list[str] = []
    seen_identifiers: dict[str, str] = {}
    valid_entries: list[dict] = []

    for index, raw_entry in enumerate(payload, start=1):
        location = f"entry {index}"
        if not isinstance(raw_entry, dict):
            problems.append(f"{location}: must be a JSON object")
            continue

        for field in _REQUIRED_STRINGS:
            value = raw_entry.get(field)
            if not isinstance(value, str) or not value.strip():
                problems.append(f"{location}: missing or empty required string field {field!r}")

        group = raw_entry.get("group")
        if isinstance(group, str) and group.strip() and group not in GROUPS:
            problems.append(
                f"{location}: unknown group {group!r}; expected one of {', '.join(GROUPS)}"
            )

        color = raw_entry.get("color")
        if isinstance(color, str) and color.strip() and not _COLOR_PATTERN.fullmatch(color):
            problems.append(
                f"{location}: color {color!r} must match ^#[0-9a-f]{{6}}$"
            )

        aliases = raw_entry.get("aliases")
        if not isinstance(aliases, list):
            problems.append(f"{location}: aliases must be a JSON array")
            aliases = []
        else:
            for alias_index, alias in enumerate(aliases, start=1):
                if not isinstance(alias, str) or not alias.strip():
                    problems.append(
                        f"{location}: alias {alias_index} must be a non-empty string"
                    )

        for field in ("requires_temporal_evidence", "human_selectable"):
            if not isinstance(raw_entry.get(field), bool):
                problems.append(f"{location}: {field} must be a boolean")

        identifiers = [("name", raw_entry.get("name"))]
        identifiers.extend(("alias", alias) for alias in aliases)
        for kind, identifier in identifiers:
            if not isinstance(identifier, str) or not identifier.strip():
                continue
            normalized = identifier.casefold()
            previous = seen_identifiers.get(normalized)
            if previous is not None:
                problems.append(
                    f"{location}: duplicate name or alias {identifier!r} conflicts with {previous}"
                )
            else:
                seen_identifiers[normalized] = f"{kind} {identifier!r}"

        valid_entries.append(raw_entry | {"aliases": aliases})

    if problems:
        details = "\n".join(f"- {problem}" for problem in problems)
        raise ValueError(f"Invalid class catalog:\n{details}")

    return tuple(
        CatalogEntry(
            name=entry["name"],
            display=entry["display"],
            color=entry["color"],
            group=entry["group"],
            description=entry["description"],
            requires_temporal_evidence=entry["requires_temporal_evidence"],
            human_selectable=entry["human_selectable"],
            aliases=tuple(entry["aliases"]),
        )
        for entry in valid_entries
    )


def catalog_entry(name: str) -> CatalogEntry:
    """Return the entry matching an exact class name or alias."""
    catalog = load_catalog()
    for entry in catalog:
        if name == entry.name or name in entry.aliases:
            return entry

    valid_names = ", ".join(entry.name for entry in catalog)
    raise KeyError(f"Unknown class {name!r}. Valid names: {valid_names}")
