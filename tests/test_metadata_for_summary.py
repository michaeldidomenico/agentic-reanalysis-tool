"""Tests of how the model that summarizes the plan matches columns to the plan.

Before the runs, the tool asks a model to summarize the plan, and the summary names
a column of the data for each outcome.  Until now the model was sent the plan and,
for each column, its name, type, share missing and some values.  Nothing said what
a column measures, and the instructions said to "pick the closest match" for a
variable with no column.  In a trial with the Benin study of Metaketa I, hypothesis
H10 of the plan used survey question Eq13, and the model named the column m13 as
its outcome.  The data dictionary says that m13 is the sex of the respondent.

The design, as Jake Bowers stated it:

1. A researcher may supply files that say which column is which variable of the
   plan, in the folder that `metadata_dir` names in config.yaml.  The model uses
   them first.
2. Without such files, the model looks for the best column.  A similar name is not
   enough: the model compares the column's type and values with what the plan says
   about the variable, and it records its choice and its reason.
3. The model may decide that no column fits.  It then leaves that analysis out and
   says so.

No test can show that a model obeys its instructions.  These tests check what the
model is sent and what it is told.  The Benin facts come from that study and are
not in this repository.  The dictionary below is made up.  No test uses the network.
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
# The tool puts the files that describe the data under this heading.
HEADING = "## Files that describe the data"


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
def sent_requests(monkeypatch):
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
    """Call `run_with_agents`, as `reanalysis run` does, with one made-up agent.

    Returns a list with the plan summary that the agent was handed.
    """
    summaries = []

    def agent(run_dir, summary):
        summaries.append(summary)
        return {"validation_status": "accepted"}

    config = load_config(project / "config.yaml")
    workspace = project / "ai_work" / "runs" / "run_0001"
    run_with_agents(config, [workspace], ["any"], agent)
    return summaries


def material(sent_requests) -> str:
    """The material that the model was sent to read, in the one request made."""
    assert len(sent_requests) == 1
    assert sent_requests[0][-1]["role"] == "user"
    return sent_requests[0][-1]["content"]


def instructions(sent_requests) -> str:
    """The instructions that the model was sent, with line breaks removed."""
    assert sent_requests[0][0]["role"] == "system"
    return " ".join(sent_requests[0][0]["content"].split())


def metadata_of(project: Path) -> Path:
    return project / "input" / "metadata"


def test_model_is_sent_the_data_dictionary(project, sent_requests):
    """The model can only use a description of the columns that it is sent.

    The file is named by its path inside the metadata folder.  The full path would
    send the name of the researcher's home folder to the model service.
    """
    (metadata_of(project) / "data_dictionary.csv").write_text(DICTIONARY)
    start_one_run(project)
    sent = material(sent_requests)
    assert DICTIONARY in sent
    assert '<file path="data_dictionary.csv">' in sent
    assert str(project) not in sent


def test_model_can_tell_each_file_from_the_plan_and_the_columns(project, sent_requests):
    """A dictionary that arrives unmarked is one more block of text.

    The files come last, under their own heading, after the list of columns.  Each
    file's text sits between a line that opens it and a line that closes it, so
    that a codebook with headings of its own does not read as part of the request.
    """
    codebook = "## Section B\nB4. Quel est votre sexe?\n"
    (metadata_of(project) / "codebook.md").write_text(codebook)
    start_one_run(project)
    sent = material(sent_requests)
    places = [
        sent.index("## Plan Extraction"),
        sent.index("## Data Schema Summary"),
        sent.index(HEADING),
        sent.index('<file path="codebook.md">'),
        sent.index(codebook),
        sent.index("</file>"),
    ]
    assert places == sorted(places)
    assert sent.count(HEADING) == 1


def test_model_is_told_how_to_match_columns_to_the_plan(project, sent_requests):
    """The three parts of the design must each be in the instructions.

    The old instruction, "pick the closest match", must be gone: it told the model
    to choose m13 for Eq13.  The phrases below are the fewest that carry the
    design.  A rewording that drops one of them drops a part of the design.
    The instructions already had the word "binary" in another rule, so the test
    asks for the two whole sentences about a binary variable.  The second of
    them names "nunique_file", the count from every row of the file, because a
    value that is rare in the file may be absent from the sample values.
    """
    (metadata_of(project) / "data_dictionary.csv").write_text(DICTIONARY)
    start_one_run(project)
    told = instructions(sent_requests)
    assert "closest" not in told
    assert "nearest" not in told
    # 1. The researcher's files come first.
    assert "first use the files that describe the data" in told
    # 2. A similar name is not enough.  The model compares values and records.
    assert "A similar name is a reason to consider a column, not a reason to choose it" in told
    assert (
        "Do not choose a column before you have compared it with what the plan says"
        " about the variable."
    ) in told
    assert (
        'The schema summary gives the column\'s type, its "nunique_file" and its sample values.'
    ) in told
    assert (
        "For example, the plan may describe a binary variable."
        ' If "nunique_file" is then above 2, do not choose the column for its name.'
    ) in told
    assert 'write which column you chose and why in the field named "decision_notes"' in told
    # 3. The model may decide that no column fits, and must say so.  The tests in
    # test_analyses_left_out.py cover how it says so.  A covariate with no column
    # does not cost the analysis: the model leaves the covariate out and says so.
    assert (
        "If no column fits the outcome or the treatment, leave that analysis out, as rule 7 says."
        " Do the same if no column fits a variable that the plan's design requires."
    ) in told
    assert (
        "If no column fits a covariate, keep the analysis."
        ' Leave that covariate out of "covariates", and say so in the field named'
        ' "decision_notes".'
    ) in told
    assert "analyses_left_out" in told


def test_the_folder_named_in_config_yaml_is_the_one_read(project, sent_requests):
    """A researcher may keep the files elsewhere and say where in config.yaml."""
    settings = project / "config.yaml"
    assert "./input/metadata" in settings.read_text()
    settings.write_text(settings.read_text().replace("./input/metadata", "./codebooks"))
    (project / "codebooks").mkdir()
    (project / "codebooks" / "data_dictionary.csv").write_text(DICTIONARY)
    start_one_run(project)
    assert DICTIONARY in material(sent_requests)


@pytest.mark.parametrize("metadata_folder", ["empty", "missing", "only a hidden file"])
def test_nothing_is_added_without_files_that_describe_the_data(
    project, sent_requests, metadata_folder,
):
    """Mike's NYCHA example has no data dictionary.

    With nothing to send, the material has no heading for such files, and the
    agent still gets a summary.  The Finder writes .DS_Store into a folder that
    someone has opened, and that file describes no data.  The instructions are the
    same with and without files, because the second and third parts of the design
    are about a project with no dictionary.
    """
    if metadata_folder == "missing":
        metadata_of(project).rmdir()
    if metadata_folder == "only a hidden file":
        (metadata_of(project) / ".DS_Store").write_text("written by the Finder")
    summaries = start_one_run(project)
    assert HEADING not in material(sent_requests)
    assert "<file" not in material(sent_requests)
    assert summaries[0] is not None
    assert summaries[0].primary_outcome == "m1"
    told_without_files = instructions(sent_requests)

    sent_requests.clear()
    metadata_of(project).mkdir(exist_ok=True)
    (metadata_of(project) / "data_dictionary.csv").write_text(DICTIONARY)
    workspace = project / "ai_work" / "runs" / "run_0002"
    run_with_agents(
        load_config(project / "config.yaml"), [workspace], ["any"],
        lambda run_dir, summary: {"validation_status": "accepted"},
    )
    assert instructions(sent_requests) == told_without_files


def test_every_text_file_is_sent_in_a_fixed_order(project, sent_requests):
    """A codebook may be a folder of files, and the same folder must give the same request.

    The summary is asked for at temperature 0, to make it as repeatable as the
    model service allows.  That needs the same request each time.  So the files go
    in the order in which Python sorts their paths, which puts capital letters
    first, and each file's text follows the line that names it.
    """
    metadata = metadata_of(project)
    (metadata / "codebook").mkdir()
    (metadata / "codebook" / "survey_questions.md").write_text("B4. Quel est votre sexe?\n")
    (metadata / "README").write_text("The codebook folder has the survey questions.\n")
    (metadata / "data_dictionary.csv").write_text(DICTIONARY)
    start_one_run(project)
    sent = material(sent_requests)
    places = [
        sent.index('<file path="README">'),
        sent.index("The codebook folder has the survey questions."),
        sent.index('<file path="codebook/survey_questions.md">'),
        sent.index("B4. Quel est votre sexe?"),
        sent.index('<file path="data_dictionary.csv">'),
        sent.index(DICTIONARY),
    ]
    assert places == sorted(places)


def test_a_long_dictionary_is_sent_whole(project, sent_requests):
    """The row that the model needs may be the last one.

    If the model service refuses a request this long, the tool goes on without a
    summary, as it does whenever the request for a summary fails.  It must not
    shorten the dictionary to get a summary.
    """
    rows = [f"q{number},Survey question number {number},free text\n" for number in range(5000)]
    long_dictionary = "column,description,codes\n" + "".join(rows) + (
        "m13,Sex of the respondent,1=man; 2=woman\n"
    )
    (metadata_of(project) / "data_dictionary.csv").write_text(long_dictionary)
    start_one_run(project)
    # Compare True or False, so that a failure does not print the whole dictionary.
    whole_dictionary_was_sent = long_dictionary in material(sent_requests)
    assert whole_dictionary_was_sent


def test_a_dictionary_saved_by_excel_on_windows_is_read(project, sent_requests):
    """Accented letters must arrive as letters, whichever way the file stores them.

    Excel on Windows saves a csv file in the encoding Windows-1252, or in UTF-8
    with a mark of three bytes at the start of the file.  The Benin survey is in
    French.  A tool that read only plain UTF-8 would leave such a dictionary out,
    and the mark would otherwise arrive glued to the name of the first column.
    """
    # The escapes are e with a circumflex, e with an acute accent, and the joined
    # letters oe of "soeur".  Windows-1252 and Latin-1 store the first two as the
    # same bytes and differ on the third, so the third shows which one was used.
    row = "m13,Sexe de l'enqu\u00eat\u00e9 ou de sa s\u0153ur,1=homme; 2=femme\n"
    (metadata_of(project) / "windows.csv").write_bytes(row.encode("cp1252"))
    (metadata_of(project) / "with_mark.csv").write_bytes(row.encode("utf-8-sig"))
    start_one_run(project)
    sent = material(sent_requests)
    assert sent.count(row) == 2
    assert "\ufeff" not in sent


def test_files_that_are_not_text_are_named_and_left_out(project, sent_requests):
    """The model reads text.  A workbook sent as raw bytes would only fill the request.

    Such a file must not cost the researcher the summary.  The material names each
    file that was left out, so that the model does not take the files it was sent
    for all of them.  This holds when the only file is one that was left out.  The
    files here are not real documents: only their first bytes are.

    The tool cannot know every kind of file by the end of its name, and Stata's
    .dta is one kind among many.  A file with a byte of value zero is not text.
    """
    metadata = metadata_of(project)
    (metadata / "codebook.pdf").write_bytes(b"%PDF-1.7\n\xff\xfe\x00\x9c binary")
    (metadata / "codebook.xlsx").write_bytes(b"PK\x03\x04\x14\x00\xff\xfe\x00\x9c")
    (metadata / "survey.dta").write_bytes(b"<stata_dta>\x00\x00release 118")
    (metadata / "codebook").mkdir()
    (metadata / "codebook" / ".DS_Store").write_bytes(b"\x00\x00Bud1")
    (metadata / ".git").mkdir()
    (metadata / ".git" / "notes.md").write_text("not for the model")
    summaries = start_one_run(project)
    sent = material(sent_requests)
    assert HEADING in sent
    for name in ("codebook.pdf", "codebook.xlsx", "survey.dta"):
        naming = [line for line in sent.splitlines() if name in line]
        assert len(naming) == 1
        assert "left out" in naming[0]
    assert "%PDF" not in sent
    assert "PK\x03" not in sent
    assert "stata_dta" not in sent
    assert ".DS_Store" not in sent
    assert str(project) not in sent
    assert "not for the model" not in sent
    assert summaries[0] is not None
