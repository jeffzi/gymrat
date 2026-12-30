"""Shared report inputs and lookups for ``gymrat.doctor`` tests.

This is test-support code, not a test module: it carries no test functions of
its own. :func:`environment_info` builds the version and platform context a
doctor report opens with, and :func:`doctor_report` and
:func:`single_check_report` build whole reports on it. :func:`find_check`,
:func:`report_check` and :func:`names_and_statuses` read checks back out of a
section or report.
"""

from __future__ import annotations

from gymrat.doctor import (
    Check,
    CheckSection,
    DoctorReport,
    EnvironmentInfo,
    create_doctor_report,
)


def environment_info() -> EnvironmentInfo:
    """The version and platform context a doctor report opens with."""
    return EnvironmentInfo(gymrat_version="0.5.0", python_version="3.13.0", platform="darwin")


def doctor_report(sections: list[CheckSection]) -> DoctorReport:
    """A doctor report over ``sections``, opened by :func:`environment_info`.

    Args:
        sections: The report's check sections, in order.

    Returns:
        The assembled report, its counts aggregated from ``sections``.
    """
    return create_doctor_report(environment_info(), sections)


def single_check_report(check: Check, title: str = "Environment") -> DoctorReport:
    """A doctor report holding ``check`` alone, in one section titled ``title``.

    Args:
        check: The report's only check.
        title: The title of the section holding it.

    Returns:
        The assembled report.
    """
    return doctor_report([CheckSection(title=title, checks=[check])])


def find_check(section: CheckSection, name: str) -> Check:
    """The first check of ``section`` named ``name``, failing the test when there is none."""
    match = next((check for check in section.checks if check.name == name), None)
    assert match is not None, f"no check named {name!r}"
    return match


def report_check(report: DoctorReport, title: str, name: str) -> Check:
    """The check named ``name`` in ``report``'s section titled ``title``, failing without one."""
    section = next((section for section in report.sections if section.title == title), None)
    assert section is not None, f"no section named {title!r}"
    return find_check(section, name)


def names_and_statuses(section: CheckSection) -> list[tuple[str, str]]:
    """Each check of ``section`` as its name and status, in order."""
    return [(check.name, check.status) for check in section.checks]
