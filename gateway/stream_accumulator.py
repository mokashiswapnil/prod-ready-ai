"""
Stream Delta Accumulation Engine.
Keyed by tool_call_id and index to prevent parsing malformed partial JSON mid-stream.
"""

import json
import logging
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field

logger = logging.getLogger("gateway.stream_accumulator")


class AccumulatedToolCall(BaseModel):
    """Represents a fully accumulated tool call once streaming deltas have finalized."""
    index: int
    tool_call_id: str
    tool_name: str
    raw_arguments: str
    arguments: Dict[str, Any] = Field(default_factory=dict)
    is_valid_json: bool = False
    parse_error: Optional[str] = None


class StreamDeltaAccumulator:
    """
    Collects streaming deltas for both content tokens and parallel tool calls.
    Guarantees zero JSON parsing attempts until the tool call delta stream terminates.
    """

    def __init__(self):
        self._content_chunks: List[str] = []
        # Keyed by integer index or tool_call_id
        self._tool_buffers: Dict[int, Dict[str, Any]] = {}
        self._id_to_index: Dict[str, int] = {}

    def add_content_delta(self, delta: str):
        """Appends text content delta."""
        if delta:
            self._content_chunks.append(delta)

    def add_tool_call_delta(
        self,
        index: int,
        tool_call_id: Optional[str] = None,
        name: Optional[str] = None,
        arguments_delta: Optional[str] = None
    ):
        """
        Accumulates partial fragments for a tool call without parsing JSON.
        """
        if index not in self._tool_buffers:
            self._tool_buffers[index] = {
                "id": tool_call_id or f"call_{index}",
                "name": name or "",
                "arguments": []
            }
            if tool_call_id:
                self._id_to_index[tool_call_id] = index
        else:
            if tool_call_id and not self._tool_buffers[index]["id"]:
                self._tool_buffers[index]["id"] = tool_call_id
            if name and not self._tool_buffers[index]["name"]:
                self._tool_buffers[index]["name"] = name

        if arguments_delta:
            self._tool_buffers[index]["arguments"].append(arguments_delta)

    def get_full_content(self) -> str:
        """Returns the joined full textual completion."""
        return "".join(self._content_chunks)

    def finalize_tool_calls(self) -> List[AccumulatedToolCall]:
        """
        Finalizes all tool calls by joining accumulated string fragments and parsing complete JSON.
        """
        finalized: List[AccumulatedToolCall] = []

        for index in sorted(self._tool_buffers.keys()):
            buf = self._tool_buffers[index]
            raw_args = "".join(buf["arguments"])
            call_id = buf["id"]
            name = buf["name"]

            parsed_args = {}
            is_valid = False
            parse_err = None

            if raw_args.strip():
                try:
                    parsed_args = json.loads(raw_args)
                    is_valid = True
                except json.JSONDecodeError as jde:
                    parse_err = f"Invalid complete JSON arguments: {jde}"
                    logger.error(f"Tool call {call_id} ({name}) argument parsing failed: {jde}")
            else:
                # Empty args is valid as empty dict
                is_valid = True

            finalized.append(
                AccumulatedToolCall(
                    index=index,
                    tool_call_id=call_id,
                    tool_name=name,
                    raw_arguments=raw_args,
                    arguments=parsed_args,
                    is_valid_json=is_valid,
                    parse_error=parse_err
                )
            )

        return finalized
