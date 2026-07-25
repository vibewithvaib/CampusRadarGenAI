import json
import re


def parse_json_response(raw_content: str):
    """
    Safely parse JSON out of an LLM response.

    Some models wrap JSON output in markdown code fences (```json ... ```)
    even when explicitly told not to. This strips those fences before
    parsing so callers don't crash on a valid-but-decorated response.
    """
    content = raw_content.strip()

    fence_match = re.search(r"```(?:json)?\s*(.*?)\s*```", content, re.DOTALL)
    if fence_match:
        content = fence_match.group(1).strip()

    return json.loads(content)
