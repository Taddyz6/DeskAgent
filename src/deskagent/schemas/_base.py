"""Primitive constraints shared by the internal wire records."""

from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, StringConstraints


class Record(BaseModel):
    model_config = ConfigDict(
        strict=True, extra="forbid", frozen=True, allow_inf_nan=False
    )


Identifier = Annotated[
    str, StringConstraints(min_length=1, max_length=128, pattern=r"^\S+$")
]
Description = Annotated[
    str, StringConstraints(min_length=1, max_length=4096, pattern=r"\S")
]
Count = Annotated[int, Field(ge=0)]
Milliseconds = Annotated[float, Field(ge=0)]
