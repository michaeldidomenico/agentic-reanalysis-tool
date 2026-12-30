"""Tests that each agent receives the files that describe the data.

A plan says what to measure, and a data file names its columns.  The two often do
not match by name.  The survey file of the Benin study of Metaketa I has columns
with names such as m1, m13 and m30, and only the data dictionary says that m13 is
the sex of the respondent.  An agent that never sees the dictionary has to guess
what each column measures.

A researcher puts such files in input/metadata.  They are not data, so the tool
must hand them to each agent without listing their columns as columns of the data.

The Benin facts come from that study's codebook and are not in this repository.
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
from reanalysis_tool.orchestrator import run_with_agents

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


def start_two_agents(project: Path, agent=None) -> tuple[Path, list[dict]]:
    """Prepare two agents' folders as `run_with_agents` does, and call each agent.

    Returns the first agent's folder and the results of both agents.
    """

    def accept(run_dir, summary):
        return {"validation_status": "accepted"}

    runs = project / "ai_work" / "runs"
    workspaces = [runs / "run_0001", runs / "run_0002"]
    config = load_config(project / "config.yaml")
    results = run_with_agents(config, workspaces, ["any", "any"], agent or accept)
    return workspaces[0], results


def test_agent_can_read_the_data_dictionary(project):
    """The dictionary must be in each agent's folder when the agent starts.

    The made-up agent here reads the dictionary as its first act.  So a tool that
    added the file after the run would fail this test.
    """
    (project / "input" / "metadata" / "data_dictionary.csv").write_text(DICTIONARY)
    read_by_agent = []

    def agent(run_dir, summary):
        dictionary = run_dir / "input" / "metadata" / "data_dictionary.csv"
        read_by_agent.append(dictionary.read_text())
        return {"validation_status": "accepted"}

    start_two_agents(project, agent)
    assert read_by_agent == [DICTIONARY, DICTIONARY]


def test_the_folder_named_in_config_yaml_is_the_one_used(project):
    """A researcher may keep the files elsewhere and say where in config.yaml.

    Mike's NYCHA example does so: its config.yaml has `metadata_dir: "./metadata"`.
    """
    settings = project / "config.yaml"
    assert './input/metadata' in settings.read_text()
    settings.write_text(settings.read_text().replace("./input/metadata", "./codebooks"))
    (project / "codebooks").mkdir()
    (project / "codebooks" / "data_dictionary.csv").write_text(DICTIONARY)
    workspace, _ = start_two_agents(project)
    received = workspace / "input" / "metadata" / "data_dictionary.csv"
    assert received.read_text() == DICTIONARY


def test_dictionary_is_not_listed_as_data(project):
    """`description` and `codes` are columns of the dictionary, not of the data.

    The agents read the list of columns in compact_schema.json, and the model that
    summarizes the plan is sent the same list.  A dictionary in input/metadata must
    add nothing to it.
    """
    (project / "input" / "metadata" / "data_dictionary.csv").write_text(DICTIONARY)
    workspace, _ = start_two_agents(project)
    schema = json.loads((workspace / "work" / "compact_schema.json").read_text())
    assert [file["filename"] for file in schema["files"]] == ["data.csv"]
    columns = [column["name"] for column in schema["files"][0]["columns"]]
    assert columns == ["m1", "m13", "treat"]
    data_files = sorted(path.name for path in (workspace / "input" / "raw_data").iterdir())
    assert data_files == ["data.csv"]


def test_agents_are_told_to_read_the_files_that_describe_the_data(project):
    """A file that no instruction mentions is a file that an agent may never open.

    Both sets of instructions list the agent's inputs, one to a line.  The folder
    must be an item in each list, as the data folder is.  The prompt gives full
    paths and TASK.md gives paths inside the agent's folder.  Only a real run can
    show that an agent obeys, so this test checks what the agent is told.
    """
    (project / "input" / "metadata" / "data_dictionary.csv").write_text(DICTIONARY)
    workspace, _ = start_two_agents(project)
    prompt = _build_run_prompt(workspace, has_spec=False)
    task = (workspace / "TASK.md").read_text()
    folder_in_prompt = f"- `{workspace.resolve() / 'input' / 'metadata'}`"
    for text, item in ((prompt, folder_in_prompt), (task, "- `input/metadata/`")):
        items = [line for line in text.splitlines() if line.startswith(item)]
        assert len(items) == 1
        assert "data dictionary" in " ".join(text.split())


@pytest.mark.parametrize("metadata_folder", ["empty", "missing"])
def test_runs_go_ahead_without_files_that_describe_the_data(project, metadata_folder):
    """Mike's NYCHA example has no data dictionary, and it must still run.

    `reanalysis init` makes input/metadata empty.  A researcher may also delete it.
    In both cases each agent finds an empty input/metadata folder, as its
    instructions say it may.
    """
    if metadata_folder == "missing":
        (project / "input" / "metadata").rmdir()
    workspace, results = start_two_agents(project)
    assert [result["validation_status"] for result in results] == ["accepted", "accepted"]
    assert list((workspace / "input" / "metadata").iterdir()) == []


def test_every_file_arrives_except_hidden_ones(project):
    """A codebook may be a folder of files of any type.  Hidden files are not part of it.

    The Finder writes .DS_Store, and editors write hidden lock files beside the
    file that is open.  A file's type does not decide whether it arrives: a
    codebook may have no extension at all.
    """
    metadata = project / "input" / "metadata"
    (metadata / "codebook").mkdir()
    (metadata / "codebook" / "survey_questions.md").write_text("B4. Quel est votre sexe?\n")
    (metadata / "README").write_text("The codebook folder has the survey questions.\n")
    (metadata / ".DS_Store").write_text("written by the Finder")
    (metadata / "codebook" / "._survey_questions.md").write_text("written by an editor")
    (metadata / ".git").mkdir()
    (metadata / ".git" / "notes.md").write_text("not for the agent")
    workspace, _ = start_two_agents(project)
    received = workspace / "input" / "metadata"
    arrived = sorted(
        path.relative_to(received).as_posix() for path in received.rglob("*") if path.is_file()
    )
    assert arrived == ["README", "codebook/survey_questions.md"]
    assert (received / "codebook" / "survey_questions.md").read_text() == (
        "B4. Quel est votre sexe?\n"
    )


def test_an_agent_cannot_change_the_researchers_files(project):
    """Each agent gets its own copy, so the run folder keeps what that agent read.

    A link would let an agent that writes to its dictionary change the original,
    and the dictionary that the next agent reads.
    """
    original = project / "input" / "metadata" / "data_dictionary.csv"
    original.write_text(DICTIONARY)

    def careless_agent(run_dir, summary):
        (run_dir / "input" / "metadata" / "data_dictionary.csv").write_text("overwritten")
        return {"validation_status": "accepted"}

    workspace, _ = start_two_agents(project, careless_agent)
    assert not original.is_symlink()
    assert original.read_text() == DICTIONARY
    assert not (workspace / "input" / "metadata" / "data_dictionary.csv").is_symlink()
