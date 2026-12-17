"""Read method names and constant methods, not model weights, from an ExecuTorch ET12 Program."""

from __future__ import annotations

import struct
from typing import BinaryIO


class _Program:
    def __init__(self, file: BinaryIO):
        self.file = file
        self.start = 0
        self.end = file.seek(0, 2)
        self._plans: list[tuple[str, int]] | None | bool = False

    def check(self, pos: int, size: int) -> None:
        if pos < self.start or pos + size > self.end:
            raise ValueError("PTE offset outside program")

    def read(self, pos: int, size: int) -> bytes:
        self.check(pos, size)
        self.file.seek(pos)
        data = self.file.read(size)
        if len(data) != size:
            raise ValueError("Truncated PTE")
        return data

    def uint32(self, pos: int) -> int:
        return int.from_bytes(self.read(pos, 4), "little")

    def target(self, pos: int) -> int:
        delta = self.uint32(pos)
        if delta < 4 or delta % 4:
            raise ValueError("Invalid FlatBuffer offset")
        return pos + delta

    def vtable(self, table: int) -> tuple[int, int, int]:
        """A table's vtable, the vtable's size and the table's size."""
        # FlatBuffers may reuse a vtable *after* its table (signed displacement).
        vtable = table - int.from_bytes(self.read(table, 4), "little", signed=True)
        vsize, object_size = struct.unpack("<HH", self.read(vtable, 4))
        self.check(vtable, vsize)
        self.check(table, object_size)
        if (vtable % 2 or vsize % 2 or vsize < 4
                or not (vtable + vsize <= table or table + object_size <= vtable)):
            raise ValueError("Invalid FlatBuffer vtable")
        return vtable, vsize, object_size

    def field_target(self, table: int, slot: int) -> int:
        vtable, vsize, object_size = self.vtable(table)
        if vsize < 6 + 2 * slot:
            raise ValueError("Invalid FlatBuffer vtable")
        field = int.from_bytes(self.read(vtable + 4 + 2 * slot, 2), "little")
        if field % 4 or not 4 <= field <= object_size - 4:
            raise ValueError("Missing or invalid PTE field")
        return self.target(table + field)

    def scalar(self, table: int, slot: int, size: int) -> bytes | None:
        """A scalar field's bytes; None where the table leaves the field at its default."""
        vtable, vsize, object_size = self.vtable(table)
        if vsize < 6 + 2 * slot:
            return None
        field = int.from_bytes(self.read(vtable + 4 + 2 * slot, 2), "little")
        if not field:
            return None
        if not 4 <= field <= object_size - size:
            raise ValueError("Invalid PTE field")
        return self.read(table + field, size)

    def plans(self) -> list[tuple[str, int]] | None:
        """The program's methods: each execution plan's name and table; None for a program this
        does not read."""
        if self._plans is False:
            self._plans = self._read_plans()
        return self._plans

    def _read_plans(self) -> list[tuple[str, int]] | None:
        if self.read(4, 4) != b"ET12":
            return None
        root = self.target(0)
        # schema/extended_header.h: eh00 restricts all FlatBuffer offsets to
        # program_size, excluding the (potentially many GB of) appended segments.
        header = self.read(8, 4)
        self.start = 8
        if header == b"eh00":
            length, program_size, segments = struct.unpack("<IQQ", self.read(12, 20))
            if length < 24 or not 8 + length <= program_size <= self.end:
                raise ValueError("Invalid extended PTE header")
            segment_size = int.from_bytes(self.read(32, 8), "little") if length >= 32 else 0
            if (segments and segments < program_size) or (segment_size and not segments):
                raise ValueError("Invalid PTE segment base")
            if segments + segment_size > self.end:
                raise ValueError("Truncated PTE segments")
            self.start, self.end = 8 + length, program_size
        elif header.startswith(b"eh"):
            return None  # Unknown extended-header format.

        # schema/program.fbs: Program.execution_plan (slot 1) is a vector of
        # ExecutionPlan tables; ExecutionPlan.name (slot 0) is a UTF-8 string.
        vector = self.field_target(root, 1)
        count = self.uint32(vector)
        if count > 256:  # Capability probing must have bounded work even for bad inputs.
            return None
        self.check(vector + 4, 4 * count)
        plans = []
        for index in range(count):
            plan = self.target(vector + 4 + 4 * index)
            name = self.field_target(plan, 0)
            size = self.uint32(name)
            if not 0 < size <= 256:
                return None
            data = self.read(name + 4, size + 1)
            if data[-1] != 0 or b"\0" in data[:-1]:
                return None
            plans.append((data[:-1].decode("utf-8"), plan))
        return plans

    def has_vision_encoder(self) -> bool:
        plans = self.plans()
        return plans is not None and any(name == "vision_encoder" for name, _ in plans)

    def int_constant(self, method: str) -> int | None:
        """The Int a constant method returns; None for a program without that method."""
        plan = next((table for name, table in self.plans() or () if name == method), None)
        if plan is None:
            return None
        # ExecutionPlan.values (slot 2) is a vector of EValues, and outputs (slot 4) the
        # indices of those the method returns: one.
        values, outputs = self.field_target(plan, 2), self.field_target(plan, 4)
        count = self.uint32(values)
        if self.uint32(outputs) != 1 or not (index := self.uint32(outputs + 4)) < count:
            raise ValueError(f"{method} does not return one value")
        value = self.target(values + 4 + 4 * index)
        # EValue.val is a KernelTypes union: its type (slot 0, Int = 2) and table (slot 1),
        # an Int whose int_val (slot 0) is a long.
        if self.scalar(value, 0, 1) != b"\x02":
            raise ValueError(f"{method} does not return an Int")
        data = self.scalar(self.field_target(value, 1), 0, 8)
        return 0 if data is None else int.from_bytes(data, "little", signed=True)


def has_vision_encoder(file: BinaryIO) -> bool:
    """Probe just the plan directory; the worker validates the executable itself."""
    return _Program(file).has_vision_encoder()


#: The constant method of a CUDA export with Helion attention kernels: the compute
#: capability (major * 10 + minor) they were compiled for, the only one the worker runs them on.
HELION_ATTENTION_CAPABILITY_METHOD = "get_helion_attention_capability"


def helion_attention_capability(file: BinaryIO) -> int | None:
    """The compute capability an export's Helion attention kernels were compiled for, as
    major * 10 + minor; None for an export without them."""
    return _Program(file).int_constant(HELION_ATTENTION_CAPABILITY_METHOD)
