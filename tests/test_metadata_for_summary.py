"""Tests that the model that summarizes the plan can look up what each column means.

Before the runs, the tool asks a model to summarize the plan, and the summary names
a column of the data for each outcome.  Until now the model was sent the plan and
the names of the columns, and nothing that says what a column measures.  In a trial
with the Benin study of Metaketa I, hypothesis H10 of the plan used survey question
Eq13, and the model named the column m13 as its outcome.  The data dictionary says
that m13 is the sex of the respondent.  Agents are told to use the summary's column
names, so one wrong name in the summary can mislead every run.

A researcher puts a data dictionary in the folder that `metadata_dir` names in
config.yaml.  The tool must send the text of the files there to the model.

The Benin facts come from that study and are not in this repository.  The
dictionary below is made up.  No test uses the network.
"""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
from click.testing import CliRunner
from openai.resources.chat.completions import Completions

from reanalysis_tool.cli import main
from reanalysis_tool.config import load_config
from reanalysis_tool.orchestrator import run_with_agents

DATA = "m1,m13,treat\n1,2,0\n0,1,1\n"
DICTIONARY = (
    "column,description,codes\n"
    "m1,Voted in the last election,1=yes; 0=no\n"
    "m13,Sex of the respondent,1=man; 2=woman\n"
    "treat,Village received the information,1=yes; 0=no\n"
)
SUMMARY = (
    '{"primary_outcome": "m1",'
    ' "estimands": [{"outcome_column": "m1", "model_family": "OLS"}]}'
)


@pytest.fixture
def project(tmp_path, monkeypatch):
    """A new project with one data file and a made-up key."""
    monkeypatch.setenv("OPENROUTER_API_KEY", "made-up-key")
    folder = tmp_path / "project"
    outcome = CliRunner().invoke(main, ["init", "--path", str(folder)])
    assert outcome.exit_code == 0, outcome.output
    (folder / "input" / "raw_data" / "data.csv").write_text(DATA)
    return folder


@pytest.fixture
def requests(monkeypatch):
    """Stand in for the model service, and keep each request that the tool sends.

    Each item is the list of messages of one request: the instructions to the
    model (role "system") and the material that the model is to read (role "user").
    """
    sent = []

    def fake_create(self, **kwargs):
        sent.append(kwargs["messages"])
        return SimpleNamespace(
            choices=[SimpleNamespace(
                finish_reason="stop", message=SimpleNamespace(content=SUMMARY),
            )],
            usage={},
        )

    monkeypatch.setattr(Completions, "create", fake_create)
    return sent


def start_one_run(project: Path) -> list:
    """Do what `reanalysis run` does before and around one agent.

    Returns the plan summary that the agent was handed.
    """
    summaries = []

    def agent(run_dir, summary):
        summaries.append(summary)
        return {"validation_status": "accepted"}

    config = load_config(project / "config.yaml")
    workspace = project / "ai_work" / "runs" / "run_0001"
    run_with_agents(config, [workspace], ["any"], agent)
    return summaries


def material(requests) -> str:
    """The material that the model was sent to read, in the one request made."""
    assert len(requests) == 1
    return requests[0][-1]["content"]


def test_model_is_sent_the_data_dictionary(project, requests):
    """The model can only use a description of the columns that it is sent."""
    (project / "input" / "metadata" / "data_dictionary.csv").write_text(DICTIONARY)
    start_one_run(project)
    sent = material(requests)
    assert DICTIONARY in sent
    assert "data_dictionary.csv" in sent


def test_model_is_told_what_the_dictionary_is_for(project, requests):
    """A dictionary that arrives unexplained is one more block of text.

    The dictionary must come under its own heading, after the list of columns, so
    that the model does not take it for part of the plan or of the data.  The
    instructions must tell the model to use it when it matches columns to the plan.
    """
    (project / "input" / "metadata" / "data_dictionary.csv").write_text(DICTIONARY)
    start_one_run(project)
    sent = material(requests)
    headings = [line for line in sent.splitlines() if line.startswith("## ")]
    assert len(headings) == 3
    assert "describe the data" in headings[2]
    assert sent.index(headings[2]) < sent.index(DICTIONARY)
    instructions = " ".join(requests[0][0]["content"].split())
    assert requests[0][0]["role"] == "system"
    assert "describe the data" in instructions


def test_the_folder_named_in_config_yaml_is_the_one_read(project, requests):
    """A researcher may keep the files elsewhere and say where in config.yaml."""
    settings = project / "config.yaml"
    assert "./input/metadata" in settings.read_text()
    settings.write_text(settings.read_text().replace("./input/metadata", "./codebooks"))
    (project / "codebooks").mkdir()
    (project / "codebooks" / "data_dictionary.csv").write_text(DICTIONARY)
    start_one_run(project)
    assert DICTIONARY in material(requests)


@pytest.mark.parametrize("metadata_folder", ["empty", "missing"])
def test_request_is_unchanged_without_files_that_describe_the_data(
    project, requests, metadata_folder,
):
    """Mike's NYCHA example has no data dictionary, and its summary must not change.

    With nothing to send, the request has the two headings that it had before, for
    the plan and for the list of columns, and the agent still gets a summary.
    """
    if metadata_folder == "missing":
        (project / "input" / "metadata").rmdir()
    summaries = start_one_run(project)
    sent = material(requests)
    headings = [line for line in sent.splitlines() if line.startswith("## ")]
    assert len(headings) == 2
    assert "describe the data" not in sent
    assert summaries[0] is not None
    assert summaries[0].primary_outcome == "m1"


def test_every_text_file_is_sent_in_a_fixed_order(project, requests):
    """A codebook may be a folder of files, and the same folder must give the same request.

    The summary is asked for at temperature 0, so that it is the same each time.
    That only holds if the request is the same each time.  So the files go in the
    order of their paths, each under its own path.
    """
    metadata = project / "input" / "metadata"
    (metadata / "codebook").mkdir()
    (metadata / "codebook" / "survey_questions.md").write_text("B4. Quel est votre sexe?\n")
    (metadata / "README").write_text("The codebook folder has the survey questions.\n")
    (metadata / "data_dictionary.csv").write_text(DICTIONARY)
    start_one_run(project)
    sent = material(requests)
    places = [
        sent.index("README"),
        sent.index("The codebook folder has the survey questions."),
        sent.index("codebook/survey_questions.md"),
        sent.index("B4. Quel est votre sexe?"),
        sent.index("data_dictionary.csv"),
        sent.index(DICTIONARY),
    ]
    assert places == sorted(places)


def test_hidden_files_and_files_that_are_not_text_are_left_out(project, requests):
    """The model reads text.  A PDF sent as raw bytes would only fill the request.

    A file that is not text must not stop the summary either.  The request names
    each file that was left out, so that the model does not assume it saw every
    file and a person who reads the request can see what was missing.
    """
    metadata = project / "input" / "metadata"
    (metadata / "data_dictionary.csv").write_text(DICTIONARY)
    (metadata / ".DS_Store").write_text("written by the Finder")
    (metadata / ".git").mkdir()
    (metadata / ".git" / "notes.md").write_text("not for the model")
    (metadata / "codebook.pdf").write_bytes(b"%PDF-1.7\n\xff\xfe\x00\x9c binary")
    summaries = start_one_run(project)
    sent = material(requests)
    assert DICTIONARY in sent
    assert "written by the Finder" not in sent
    assert "not for the model" not in sent
    assert "%PDF" not in sent
    left_out = [line for line in sent.splitlines() if "codebook.pdf" in line]
    assert len(left_out) == 1
    assert "not text" in left_out[0]
    assert ".DS_Store" not in sent
    assert summaries[0] is not None
