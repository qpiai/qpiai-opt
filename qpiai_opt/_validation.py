"""Shared validation syntax for Python and JSON Schema."""

# The characters stripped by Python str.strip(), expressed without the regex
# engine's definition of \s (which differs in JavaScript).
_STRIP_WHITESPACE = r"[\t-\r\x1c-\x20\x85\xa0\u1680\u2000-\u200a\u2028\u2029\u202f\u205f\u3000]"


def _padded_token(pattern: str) -> str:
    return rf"^{_STRIP_WHITESPACE}*(?:{pattern}){_STRIP_WHITESPACE}*$"


def _coefficient_mapping(value, field, *, indexed=False):
    """Read the JSON array of key/coefficient pairs without conflating tuple keys."""

    if not isinstance(value, list):
        return value
    result = {}
    for entry in value:
        if not isinstance(entry, (list, tuple)) or len(entry) != 2:
            raise ValueError(f"{field} must contain key/coefficient pairs")
        key, coefficient = entry
        if not indexed:
            if not isinstance(key, (list, tuple)):
                raise ValueError(f"{field} keys must be arrays of variables")
            key = tuple(key)
        try:
            if key in result:
                raise ValueError(f"{field} repeats key {key!r}")
            result[key] = coefficient
        except TypeError as exc:
            raise ValueError(f"{field} contains an invalid key") from exc
    return result
