"""Question-only rewrites for explicit bridge and comparison constructions."""

import re

from .contracts import QuestionType


def _bridge(question: str) -> tuple[str, str] | None:
    named_relation = re.fullmatch(
        r"(?:What|Which) .+? was (.+?) (a friend and associate|an associate|a friend|a colleague) of\?",
        question,
        flags=re.IGNORECASE,
    )
    if named_relation:
        name, relation = named_relation.groups()
        return f"Who was {name} {relation} of?", "What was {bridge}'s profession?"

    architecture = re.fullmatch(
        r"((?:the|an?) .+?) (?:features?|uses?) (?:what|which) (?:style of architecture|architectural style)\?",
        question,
        flags=re.IGNORECASE,
    )
    if architecture:
        description = architecture[1]
        return f"What place is described by these details: {description}?", (
            "What architectural style does {bridge} feature?"
        )

    activity = re.fullmatch(
        r"(What|Which) (.+?) did (?:this|the) (.+?) who (.+?) "
        r"(participate(?:d)?|compete(?:d)?|play(?:ed)?|perform(?:ed)?) (in .+)\?",
        question,
        flags=re.IGNORECASE,
    )
    if activity:
        wh, target, person, description, verb, tail = activity.groups()
        verb = {
            "participated": "participate",
            "competed": "compete",
            "played": "play",
            "performed": "perform",
        }.get(verb.lower(), verb.lower())
        if verb in {"participate", "compete"} and re.fullmatch(r"in \d{4}", tail):
            tail = f"in during {tail[3:]}"
        return f"Who was the {person} who {description}?", f"{wh} {target} did {{bridge}} {verb} {tail}?"

    birthplace = re.fullmatch(r"Where was .+? born who (.+)\?", question, flags=re.IGNORECASE)
    if birthplace:
        return f"Who {birthplace[1]}?", "Where was {bridge} born?"

    cast_birth = re.fullmatch(
        r"Which (?:star|actor|actress|cast member) (?:of|in|from) (.+?) was born (?:in|on) .+\?",
        question,
        flags=re.IGNORECASE,
    )
    if cast_birth:
        return f"Who starred in {cast_birth[1]}?", "When was {bridge} born?"
    return None


def _comparison(question: str) -> tuple[str, str] | None:
    placed = re.fullmatch(
        r"Are (.+?) and (.+?) (?:located|situated) in the same (.+)\?",
        question,
        flags=re.IGNORECASE,
    )
    if placed:
        left, right, place_type = placed.groups()
        return (
            f"Which {place_type} is {left} located in?",
            f"Which {place_type} is {right} located in?",
        )

    apposition = re.fullmatch(
        r"Which [^,?]+, (?:the )?(.+?) or (.+?), (is|was|has|had|can|could) (.+)\?",
        question,
        flags=re.IGNORECASE,
    )
    if apposition:
        left, right, auxiliary, predicate = apposition.groups()
        auxiliary = auxiliary.capitalize()
        return f"{auxiliary} {left} {predicate}?", f"{auxiliary} {right} {predicate}?"

    pair = re.fullmatch(r"([^,?]+), (.+?) or (.+)\?", question, flags=re.IGNORECASE)
    if not pair:
        return None
    head, left, right = pair.groups()
    if not re.match(r"Which\b", head, flags=re.IGNORECASE):
        return None

    order = re.fullmatch(
        r"Which .+? was (.+?) (?:first|last|earlier|later|before the other)",
        head,
        flags=re.IGNORECASE,
    )
    if order:
        return f"When was {left} {order[1]}?", f"When was {right} {order[1]}?"
    if head.lower().endswith(" lived longer"):
        return f"How long did {left} live?", f"How long did {right} live?"

    name_attribute = re.fullmatch(
        r"Which .+?['’]s name (describes|reflects|indicates) (.+)",
        head,
        flags=re.IGNORECASE,
    )
    if name_attribute:
        verb, attribute = name_attribute.groups()
        verb = verb.lower().removesuffix("s")
        return (
            f"Does the name of {left} {verb} {attribute}?",
            f"Does the name of {right} {verb} {attribute}?",
        )
    return None


def propose(question: str, question_type: QuestionType) -> tuple[str, str] | None:
    """Return a candidate only for a supported construction using its actual words."""
    question = " ".join(question.split())
    return _bridge(question) if question_type == "bridge" else _comparison(question)
