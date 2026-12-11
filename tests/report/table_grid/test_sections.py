"""Tests for a table's section planning.

The ``plan_sections`` function groups metrics into kind sections.  Group
membership derives from ``gymrat.metric_name.parse`` applied to the full metric
name (the dict key), not from the ``short_name`` field. ``plan_table_skeleton``
turns those sections into a table's body, tagging a non-gating kind from the
run's config, and names each row by its label once the table is grouped.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from gymrat.config import KindEntry
from gymrat.report.format import MetricCellParts
from gymrat.report.table_grid import (
    GroupBlock,
    MetricBlock,
    TitleLine,
    plan_sections,
    plan_table_skeleton,
)
from tests.report._verdicts import metric_meta

if TYPE_CHECKING:
    from gymrat.model import ResolvedMetricMeta

# ---------------------------------------------------------------------------
# plan_sections — contract-derived groups from metric name
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _Row:
    """Minimal row the measure callback produces, carrying enough to assert on."""

    name: str
    group: str | None

    @property
    def label(self) -> str:
        """The row's name indented under its group."""
        return f"  {self.name}"


@dataclass(frozen=True, slots=True)
class _FakeMetric:
    """Satisfies the ``SectionedMetric`` protocol: one ``.meta`` attribute."""

    meta: ResolvedMetricMeta


def _measure(name: str, group: str | None, metric: _FakeMetric) -> _Row:
    return _Row(name=name, group=group)


def _metric(*, kind: str = "time") -> _FakeMetric:
    return _FakeMetric(meta=metric_meta("x", kind=kind))


def _value_of(_row: _Row) -> MetricCellParts:
    return MetricCellParts(magnitude="1ms", spread="1%")


def test_plan_sections_when_group_members_interleave_does_gather_them_in_the_first_block():
    # The group derives from the metric name key, not short_name:
    # "entity/spawn#time" → group "entity".
    layout = plan_sections(
        {
            "entity/spawn#time": _metric(),
            "fib#time": _metric(),
            "render/frame#time": _metric(),
            "entity/remove#time": _metric(),
        },
        _measure,
    )

    (section,) = layout.sections
    assert section.blocks == [
        GroupBlock(
            group="entity",
            metrics=[
                _Row(name="entity/spawn#time", group="entity"),
                _Row(name="entity/remove#time", group="entity"),
            ],
        ),
        MetricBlock(metric=_Row(name="fib#time", group=None)),
        GroupBlock(group="render", metrics=[_Row(name="render/frame#time", group="render")]),
    ]


def test_plan_sections_when_group_spans_kinds_does_open_one_block_per_section():
    layout = plan_sections(
        {
            "entity/spawn#time": _metric(kind="time"),
            "entity/spawn#memory": _metric(kind="memory"),
        },
        _measure,
    )

    assert [section.blocks for section in layout.sections] == [
        [GroupBlock(group="entity", metrics=[_Row(name="entity/spawn#time", group="entity")])],
        [GroupBlock(group="entity", metrics=[_Row(name="entity/spawn#memory", group="entity")])],
    ]


# ---------------------------------------------------------------------------
# plan_table_skeleton — a single kind's informational tag
# ---------------------------------------------------------------------------


def test_plan_table_skeleton_when_sole_kind_switched_off_in_config_does_tag_it_from_that_config():
    layout = plan_sections(
        {"decode#time": _FakeMetric(meta=metric_meta("decode", kind="time", gating=False))},
        _measure,
    )
    config_kinds = {"time": KindEntry(gating=False)}

    skeleton = plan_table_skeleton(layout, None, config_kinds, _value_of, "main")

    title = skeleton.body[0]
    assert isinstance(title, TitleLine)
    assert "(config: kinds.time.gating = false)" in title.text


# ---------------------------------------------------------------------------
# plan_table_skeleton — how a table names its rows
# ---------------------------------------------------------------------------


def test_plan_table_skeleton_when_kinds_differ_without_groups_does_name_rows_by_their_label():
    layout = plan_sections(
        {"decode#time": _metric(kind="time"), "encode#memory": _metric(kind="memory")},
        _measure,
    )
    (row, _) = layout.ordered

    skeleton = plan_table_skeleton(layout, None, None, _value_of, "main")

    assert skeleton.name_cell(row) == row.label
