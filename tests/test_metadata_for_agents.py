"""Tests that each agent receives the files that describe the data.

A plan says what to measure, and a data file names its columns.  The two often do
not match by name.  The survey file of the Benin study of Metaketa I has columns
with names such as m1, m13 and m30, and only the data dictionary says that m13 is
the sex of the respondent.  An agent that never sees the dictionary has to guess
what each column measures.

A researcher puts such files in input/metadata.  They are not data, so the tool
must hand them to each agent without listing their columns as columns of the data.

The dictionary below is made up.  No test uses the network.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest
from click.testing import CliRunner

from reanalysis_tool.cli import main
from reanalysis_tool.config import load_config
from reanalysis_tool.opencode_runner import _build_run_prompt
from reanalysis_tool.orchestrator import TASK_INSTRUCTIONS, run_with_agents

DATA = "m1,m13,treat\n1,2,0\n0,1,1\n"
DICTIONARY = (
    "column,description,codes\n"
    "m1,Voted in the last election,1=yes; 0=no\n"
    "m13,Sex of the respondent,1=man; 2=woman\n"
    "treat,Village received the information,1=yes; 0=no\n"
)


@pytest.fixture
def project(tmp_path, monkeypatch):
    """A new project with one data file, and no model to write a plan summary."""

    def no_summary(*args, **kwargs):
        raise RuntimeError("These tests ask no model for a summary.")

    monkeypatch.setattr("reanalysis_tool.orchestrator.extract_analysis_spec", no_summary)
    folder = tmp_path / "project"
    outcome = CliRunner().invoke(main, ["init", "--path", str(folder)])
    assert outcome.exit_code == 0, outcome.output
    (folder / "input" / "raw_data" / "data.csv").write_text(DATA)
    return folder


def start_one_agent(project: Path, agent=None) -> tuple[Path, list[dict]]:
    """Prepare one agent's folder as `reanalysis run` does, and call the agent."""

    def accept(run_dir, summary):
        return {"validation_status": "accepted"}

    workspace = project / "ai_work" / "runs" / "run_0001"
    config = load_config(project / "config.yaml")
    results = run_with_agents(config, [workspace], ["any"], agent or accept)
    return workspace, results


def test_agent_can_read_the_data_dictionary(project):
    """The dictionary must be in the agent's folder when the agent starts.

    The made-up agent here reads the dictionary as its first act, as a real agent
    would.  So a tool that added the file after the run would fail this test.
    """
    (project / "input" / "metadata" / "data_dictionary.csv").write_text(DICTIONARY)
    read_by_agent = []

    def agent(run_dir, summary):
        dictionary = run_dir / "input" / "metadata" / "data_dictionary.csv"
        read_by_agent.append(dictionary.read_text())
        return {"validation_status": "accepted"}

    start_one_agent(project, agent)
    assert read_by_agent == [DICTIONARY]


def test_dictionary_is_not_listed_as_data(project):
    """`description` and `codes` are columns of the dictionary, not of the data.

    The agents and the model that summarizes the plan read the list of columns in
    compact_schema.json.  A dictionary in input/metadata must add nothing to it.
    """
    (project / "input" / "metadata" / "data_dictionary.csv").write_text(DICTIONARY)
    workspace, _ = start_one_agent(project)
    schema = json.loads((workspace / "work" / "compact_schema.json").read_text())
    assert [file["filename"] for file in schema["files"]] == ["data.csv"]
    columns = [column["name"] for column in schema["files"][0]["columns"]]
    assert columns == ["m1", "m13", "treat"]
    data_files = sorted(path.name for path in (workspace / "input" / "raw_data").iterdir())
    assert data_files == ["data.csv"]


def test_agents_are_told_to_read_the_files_that_describe_the_data(project):
    """A file that no instruction mentions is a file that an agent may never open.

    The prompt gives the full path, because OpenCode starts the agent outside its
    own folder.  TASK.md gives the path inside the agent's folder.
    """
    (project / "input" / "metadata" / "data_dictionary.csv").write_text(DICTIONARY)
    workspace, _ = start_one_agent(project)
    prompt = " ".join(_build_run_prompt(workspace, has_spec=False).split())
    task = " ".join((workspace / "TASK.md").read_text().split())
    assert task == " ".join(TASK_INSTRUCTIONS.split())
    assert str(workspace.resolve() / "input" / "metadata") in prompt
    assert "`input/metadata/`" in task
    for text in (prompt, task):
        assert "data dictionary" in text
        assert "Read every file" in text
        assert "before you choose columns" in text


@pytest.mark.parametrize("metadata_folder", ["empty", "missing"])
def test_runs_go_ahead_without_files_that_describe_the_data(project, metadata_folder):
    """Mike's NYCHA example has no data dictionary, and it must still run.

    `reanalysis init` makes input/metadata empty.  A researcher may also delete it.
    In both cases the agent finds an empty input/metadata folder, so the
    instruction to read every file there asks it for nothing.
    """
    if metadata_folder == "missing":
        (project / "input" / "metadata").rmdir()
    workspace, results = start_one_agent(project)
    assert [result["validation_status"] for result in results] == ["accepted"]
    assert list((workspace / "input" / "metadata").iterdir()) == []


def test_files_in_subfolders_arrive_and_hidden_files_do_not(project):
    """A codebook may come as a folder of files.  Finder's .DS_Store is no codebook."""
    metadata = project / "input" / "metadata"
    (metadata / "codebook").mkdir()
    (metadata / "codebook" / "survey_questions.md").write_text("B4. Quel est votre sexe?\n")
    (metadata / ".DS_Store").write_text("written by the Finder")
    (metadata / ".git").mkdir()
    (metadata / ".git" / "config").write_text("not for the agent")
    workspace, _ = start_one_agent(project)
    received = workspace / "input" / "metadata"
    arrived = sorted(
        str(path.relative_to(received)) for path in received.rglob("*") if path.is_file()
    )
    assert arrived == ["codebook/survey_questions.md"]
    assert (received / "codebook" / "survey_questions.md").read_text() == (
        "B4. Quel est votre sexe?\n"
    )


def test_dictionary_arrives_where_links_are_not_allowed(project, monkeypatch):
    """Some computers refuse symbolic links, as Windows does by default.

    The tool then has to copy the file, as it already does for the data files.
    """

    def refuse(self, target, target_is_directory=False):
        raise OSError("This computer does not allow symbolic links.")

    monkeypatch.setattr(Path, "symlink_to", refuse)
    (project / "input" / "metadata" / "data_dictionary.csv").write_text(DICTIONARY)
    workspace, _ = start_one_agent(project)
    received = workspace / "input" / "metadata" / "data_dictionary.csv"
    assert not received.is_symlink()
    assert received.read_text() == DICTIONARY


def test_the_researchers_files_are_left_as_they_were(project):
    """The agent gets a link or a copy.  The tool must not move or change the original."""
    original = project / "input" / "metadata" / "data_dictionary.csv"
    original.write_text(DICTIONARY)
    start_one_agent(project)
    assert not original.is_symlink()
    assert original.read_text() == DICTIONARY
