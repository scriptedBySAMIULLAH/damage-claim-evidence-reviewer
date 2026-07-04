import sys
sys.path.insert(0, "code")

from core.decision import derive_claim_status, derive_supporting_image_ids, build_justification

cases = [
    # (description, part_visible, quality, damage, observations)
    ("part not visible",
     False, True, "yes",
     [{"image_id": "img_1", "shows_claimed_part": True, "shows_damage": True}]),

    ("part visible, quality insufficient",
     True, False, "yes",
     [{"image_id": "img_1", "shows_claimed_part": True, "shows_damage": True}]),

    ("part visible, quality ok, damage=no — contradicted with clean image",
     True, True, "no",
     [{"image_id": "img_1", "shows_claimed_part": True, "shows_damage": False}]),

    ("part visible, quality ok, damage=yes, two images",
     True, True, "yes",
     [{"image_id": "img_1", "shows_claimed_part": True,  "shows_damage": True},
      {"image_id": "img_2", "shows_claimed_part": False, "shows_damage": False}]),

    ("part visible, quality ok, damage=ambiguous",
     True, True, "ambiguous",
     [{"image_id": "img_1", "shows_claimed_part": True, "shows_damage": False}]),

    ("not_enough_information even when obs has shows_damage=True",
     False, True, "yes",
     [{"image_id": "img_1", "shows_claimed_part": True, "shows_damage": True},
      {"image_id": "img_2", "shows_claimed_part": True, "shows_damage": True}]),

    ("contradicted: one clean image, one wrong-object image",
     True, True, "no",
     [{"image_id": "img_1", "shows_claimed_part": True,  "shows_damage": False},
      {"image_id": "img_2", "shows_claimed_part": False, "shows_damage": False}]),
]

for desc, pv, qs, dpv, obs in cases:
    status = derive_claim_status(pv, qs, dpv)
    ids    = derive_supporting_image_ids(obs, status)
    just   = build_justification(status, "dent", "rear_bumper", ids)
    print(f"CASE: {desc}")
    print(f"  claim_status         : {status}")
    print(f"  supporting_image_ids : {ids}")
    print(f"  justification        : {just}")
    print()
