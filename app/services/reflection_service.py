from app.ai.llm import llm
from app.ai.parsing import parse_json_response
from app.ai.prompts import REFLECTION_PROMPT


def reflect_recommendations(
    source_profile: str,
    recommendations: list[str]
) -> dict:
    prompt = REFLECTION_PROMPT.format(
        source_profile=source_profile,
        recommendations="\n\n".join(recommendations)
    )

    response = llm.invoke(prompt)

    reflection = parse_json_response(response.content)

    return reflection