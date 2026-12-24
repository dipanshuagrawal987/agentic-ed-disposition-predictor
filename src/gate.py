"""Human-in-the-loop gate."""


def gate(needs_human: bool, meta_probs, prediction: int) -> tuple[str, list[str]]:
    reasons = []
    if needs_human:
        reasons.append("validator could not fix the extracted fields")
    if max(meta_probs) < 0.50:
        reasons.append(f"low confidence (top probability {max(meta_probs):.0%} < 50%)")
    if prediction in (3, 5):
        reasons.append("Transferred/Fatality predictions are screening flags, not decisions")
    return ("human" if reasons else "auto"), reasons
