"""MR schema: the fixed format that every generated metamorphic relation (MR) must follow."""
from typing import Literal

from pydantic import BaseModel, Field, model_validator

# Object classes that YOLOv10 (trained on COCO) can detect and that appear in road scenes.
ObjectClass = Literal[
    "person", "bicycle", "car", "motorcycle", "bus", "truck", "traffic light", "stop sign"
]

# Places where one object can be inserted. Every rule in data/rules.csv can use at least one.
Region = Literal[
    "pedestrian_crossing",
    "lane_before_crosswalk",
    "near_intersection",
    "road_center",
    "left_roadside",
    "right_roadside",
]

# Plain-language meaning of each region. These go into the prompts so the LLM knows what each value means.
REGION_DESCRIPTIONS = {
    "pedestrian_crossing": "on the marked crosswalk",
    "lane_before_crosswalk": "in a driving lane just before the crosswalk, where vehicles stop",
    "near_intersection": "inside the intersection or at its edge",
    "road_center": "in a driving lane, away from crossings and intersections",
    "left_roadside": "on the left kerb or sidewalk",
    "right_roadside": "on the right kerb or sidewalk",
}


class MetamorphicRelation(BaseModel):
    """One MR, as the LLM must return it (in JSON)."""

    mr_type: Literal["Preservation", "Addition"] = Field(
        description="Preservation: the target count stays the same. Addition: it increases by one."
    )
    given: str = Field(min_length=1, description="The source scene the MR applies to.")
    when: str = Field(min_length=1, description="The single object that is inserted, and where.")
    then: str = Field(min_length=1, description="The expected change in the count of the target class.")
    inserted_object: ObjectClass
    insertion_region: Region
    target_object: ObjectClass = Field(description="The class whose detections are counted.")
    expected_change: Literal["no_change", "plus_one_inserted_class"]
    rationale: str = Field(
        min_length=1,
        description="Why the MR follows from the rule. State any limitation of testing the rule with 2D insertion.",
    )

    @model_validator(mode="after")
    def check_type_consistency(self):
        if self.mr_type == "Preservation":
            if self.expected_change != "no_change":
                raise ValueError("A Preservation MR must have expected_change 'no_change'")
            if self.inserted_object == self.target_object:
                raise ValueError("A Preservation MR must insert a class different from the target class")
        else:  # Addition
            if self.expected_change != "plus_one_inserted_class":
                raise ValueError("An Addition MR must have expected_change 'plus_one_inserted_class'")
            if self.inserted_object != self.target_object:
                raise ValueError("An Addition MR must insert the target class itself")
        return self