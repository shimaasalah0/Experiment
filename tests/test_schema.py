import pytest
from pydantic import ValidationError

from src.schema import MetamorphicRelation

# A correct Addition MR (based on R1). Each test changes one field of it.
GOOD_ADDITION = {
    "mr_type": "Addition",
    "given": "A road scene with a marked crosswalk and no traffic lights",
    "when": "One person is inserted on the crosswalk",
    "then": "The number of detected persons increases by exactly one",
    "inserted_object": "person",
    "insertion_region": "pedestrian_crossing",
    "target_object": "person",
    "expected_change": "plus_one_inserted_class",
    "rationale": "R1 requires drivers to protect pedestrians using the crossing, so they must be detected",
}

GOOD_PRESERVATION = {
    **GOOD_ADDITION,
    "mr_type": "Preservation",
    "when": "One car is inserted on the right roadside, not covering any person",
    "then": "The number of detected persons stays the same",
    "inserted_object": "car",
    "insertion_region": "right_roadside",
    "expected_change": "no_change",
}


def test_good_addition_is_accepted():
    MetamorphicRelation(**GOOD_ADDITION)


def test_good_preservation_is_accepted():
    MetamorphicRelation(**GOOD_PRESERVATION)


def test_unknown_region_is_rejected():
    with pytest.raises(ValidationError):
        MetamorphicRelation(**{**GOOD_ADDITION, "insertion_region": "level_crossing"})


def test_unknown_object_is_rejected():
    with pytest.raises(ValidationError):
        MetamorphicRelation(**{**GOOD_ADDITION, "inserted_object": "dog", "target_object": "dog"})


def test_addition_with_different_target_is_rejected():
    with pytest.raises(ValidationError):
        MetamorphicRelation(**{**GOOD_ADDITION, "target_object": "car"})


def test_preservation_with_plus_one_is_rejected():
    with pytest.raises(ValidationError):
        MetamorphicRelation(**{**GOOD_PRESERVATION, "expected_change": "plus_one_inserted_class"})


def test_preservation_inserting_target_class_is_rejected():
    with pytest.raises(ValidationError):
        MetamorphicRelation(**{**GOOD_PRESERVATION, "inserted_object": "person"})


def test_empty_rationale_is_rejected():
    with pytest.raises(ValidationError):
        MetamorphicRelation(**{**GOOD_ADDITION, "rationale": ""})