from core.constants import ALLOWED_CLAIM_STATUSES

# Only possible_manipulation overrides claim_status — it's a fraud/trust signal,
# not a visibility judgment. wrong_object and claim_mismatch are informational only.
_MANIPULATION_FLAG = "possible_manipulation"


def derive_part_visible(image_observations: list[dict]) -> bool:
    """True if ANY observation has shows_claimed_part=True."""
    return any(obs.get("shows_claimed_part") for obs in image_observations)


def triggered_override(
    risk_flags: list[str],
    part_visible: bool | None = None,
) -> str | None:
    """Return the override reason, or None."""
    risk_flags = risk_flags or []
    if _MANIPULATION_FLAG in risk_flags:
        return _MANIPULATION_FLAG
    return None


def derive_claim_status(
    part_visible: bool,
    image_quality_sufficient: bool,
    damage_present_on_visible_part: str,
    risk_flags: list[str] | None = None,
    image_observations: list[dict] | None = None,
) -> str:
    risk_flags = risk_flags or []
    image_observations = image_observations or []

    # Only possible_manipulation forces not_enough_information regardless of visuals.
    if _MANIPULATION_FLAG in risk_flags:
        return "not_enough_information"
    if not part_visible:
        return "not_enough_information"

    # FIX 3 (kept): a confident "yes"/"no" from Gemini is respected even when
    # it marked quality insufficient -- only an uncommitted ("ambiguous", or
    # invalid) verdict falls back to the quality gate.
    committed = damage_present_on_visible_part in ("yes", "no")
    if not image_quality_sufficient and not committed:
        return "not_enough_information"

    return {
        "yes":       "supported",
        "no":        "contradicted",
        "ambiguous": "not_enough_information",
    }.get(damage_present_on_visible_part, "not_enough_information")


def derive_supporting_image_ids(
    image_observations: list[dict],
    claim_status: str,
    override_flag: str | None = None,
) -> str:
    if claim_status == "supported":
        ids = [obs["image_id"] for obs in image_observations if obs.get("shows_damage")]
    elif claim_status == "contradicted":
        ids = [
            obs["image_id"] for obs in image_observations
            if obs.get("shows_claimed_part") and not obs.get("shows_damage")
        ]
    elif claim_status == "not_enough_information":
        if override_flag:
            # All images are relevant to explaining the mismatch/ambiguity
            ids = [obs["image_id"] for obs in image_observations]
        else:
            # part not visible or quality insufficient — nothing to point to
            return "none"
    else:
        ids = []
    return ";".join(ids) if ids else "none"


def build_justification(
    claim_status: str,
    issue_type: str,
    object_part: str,
    supporting_image_ids: str,
) -> str:
    verb = {
        "supported":              "supports",
        "contradicted":           "contradicts",
        "not_enough_information": "does not provide enough information to confirm or deny",
    }.get(claim_status, "does not provide enough information to confirm or deny")

    ids = supporting_image_ids if supporting_image_ids != "none" else "the submitted image(s)"
    return (
        f"Based on {ids}, the {object_part} shows {issue_type}, "
        f"which {verb} the claim."
    )
