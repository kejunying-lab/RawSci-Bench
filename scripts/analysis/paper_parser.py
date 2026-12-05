"""Answer parsing changes approved on 2 December, applied to the frozen scorer."""

import re

MARKED_LINE = re.compile(
    r"^[ \t]*(?P<mark>`+|\*{1,3}|_{1,3})(?P<answer>ANSWER[ \t]*:[^\r\n]*?)"
    r"(?P=mark)[ \t]*(?=\r?$)",
    re.I | re.M,
)
# Tokenize JSON strings and their escapes without consuming text outside strings.
JSON_TOKEN = re.compile(r'"|\\(?:u[0-9a-fA-F]{4}|["\\/bfnrt])|\\', re.ASCII)


def literal_backslashes(payload):
    """Escape bare backslashes inside strings, preserving valid JSON escapes."""
    inside = False
    chunks = []
    start = 0
    for match in JSON_TOKEN.finditer(payload):
        token = match[0]
        if token == '"':
            inside = not inside
        elif inside and token == "\\":
            chunks.extend((payload[start:match.end()], "\\"))
            start = match.end()
    return "".join([*chunks, payload[start:]]) if chunks else payload


def install(tool):
    previous = tool["parse_answer"]
    decode = tool["decode_structured"]
    payload = tool["structured_payload"]
    marker = tool["STRUCTURED_ANSWER"]
    end_marker = tool["STRUCTURED_END"]
    json_marker = tool["JSON_ANSWER_MARKER"]
    json_prefix = tool["JSON_ANSWER_PREFIX"]

    def parse_answer(response, target, metric=None, candidates=()):
        marked = list(MARKED_LINE.finditer(response))
        if marked:
            final = marked[-1]
            plain_lines = (
                marker.finditer(response) if target["type"] == "structured"
                else tool["ANSWER"].finditer(response)
            )
            if not any(line.start() > final.start() for line in plain_lines):
                response = response[:final.start()] + final["answer"] + response[final.end():]
        parsed = previous(response, target, metric, candidates)
        if parsed is not None or target.get("format") != "json" or "\\" not in response:
            return parsed

        markers = list(marker.finditer(response))
        start = markers[-1].end() if markers else 0
        end = end_marker.search(response, start)
        candidate = payload(response[start:end.start() if end else None])
        limit = target.get("max_chars", 20_000)
        if len(candidate) <= limit:
            repaired = literal_backslashes(candidate)
            if repaired != candidate:
                parsed = decode(repaired, {**target, "max_chars": len(repaired)})
                if parsed is not None:
                    return parsed

        markers = list(json_marker.finditer(response))
        start = markers[-1].end() if markers else 0
        start = json_prefix.match(response, start).end()
        candidate = response[start:start + limit]
        if candidate.startswith(("{", "[")):
            repaired = literal_backslashes(candidate)
            if repaired != candidate:
                return decode(repaired, {**target, "max_chars": len(repaired)}, prefix=True)
        return None

    tool["parse_answer"] = parse_answer
    return previous
