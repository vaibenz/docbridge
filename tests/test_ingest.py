import json
import shutil

import pytest

from docbridge.graph import RagPipeline
from docbridge.ingest.chunker import chunk_text, split_sentences
from docbridge.ingest.pdf import load_pdf, strip_boilerplate
from docbridge.ingest.pipeline import ingest_folder, parse_folder
from docbridge.ingest.tables import load_csv, rows_to_chunks
from docbridge.ingest.text import load_text
from docbridge.llm import OfflineLLM
from docbridge.store import MemoryStore

from .conftest import CORPUS


def test_split_sentences_keeps_decimals():
    assert split_sentences("The budget is 4.5 percent. Bonus is one month.") == [
        "The budget is 4.5 percent.", "Bonus is one month."]


def test_split_sentences_ends_a_sentence_after_a_closing_quote_or_bracket():
    # A full stop inside quotes or brackets used to glue the next sentence on, so overlap carried both.
    assert split_sentences('Write "approved." Then it is paid. Keep receipts (for audit.) "Lost" ones need a form.') == [
        'Write "approved."', "Then it is paid.", "Keep receipts (for audit.)", '"Lost" ones need a form.']
    assert split_sentences("Say \u201cyes.\u201d (See the form.) Done.") == ["Say \u201cyes.\u201d", "(See the form.)", "Done."]


def test_chunks_respect_budget_and_overlap():
    text = " ".join(f"Sentence number {i} has exactly seven words." for i in range(30))
    chunks = chunk_text(text, max_words=40, overlap_sentences=1)
    assert len(chunks) > 1
    assert all(len(c.split()) <= 47 for c in chunks)
    for a, b in zip(chunks, chunks[1:]):
        assert split_sentences(a)[-1] == split_sentences(b)[0]  # one sentence of overlap


def test_a_sentence_longer_than_the_budget_is_split():
    # Text with no sentence breaks, like a flattened PDF table, used to come back as one huge chunk.
    run_on = " ".join(f"cell{i}" for i in range(500))
    chunks = chunk_text(f"Intro sentence here. {run_on}. Closing sentence.", max_words=40, overlap_sentences=1)
    assert len(chunks) > 10
    assert all(len(c.split()) <= 80 for c in chunks)  # the budget plus at most one carried over piece
    words = {w.rstrip(".") for w in " ".join(chunks).split()}
    assert all(f"cell{i}" in words for i in range(500))  # nothing dropped


def test_no_chunk_is_repeated_whole_in_the_next():
    # A chunk of a single sentence used to be closed and then carried whole as the next one's overlap,
    # so its text was indexed twice and could take two of the top k places: here the first 90 cells
    # came back alone and again at the start of the next chunk.
    run_on = " ".join(f"cell{i}" for i in range(200)) + ". Short end."
    chunks = chunk_text(run_on, max_words=90, overlap_sentences=1)
    for a, b in zip(chunks, chunks[1:]):
        assert a not in b, (a[:40], b[:40])
    words = {w.rstrip(".") for w in " ".join(chunks).split()}
    assert all(f"cell{i}" in words for i in range(200))  # nothing dropped
    # Two long sentences that do not fit in one chunk together are still read across their boundary.
    alpha, beta = "Alpha " + " ".join(["alpha"] * 49) + ".", "Beta " + " ".join(["beta"] * 49) + "."
    chunks = chunk_text(f"{alpha} {beta} Gamma ends here.", max_words=90, overlap_sentences=1)
    assert chunks == [f"{alpha} {beta}", f"{beta} Gamma ends here."]


@pytest.mark.parametrize("kw", [{"max_words": 0}, {"max_words": -5}, {"overlap_sentences": -1}])
def test_a_budget_below_one_or_a_negative_overlap_is_refused(kw):
    with pytest.raises(ValueError):
        chunk_text("One two three. Four five six. Seven eight nine.", **kw)


def test_no_overlap_repeats_nothing():
    chunks = chunk_text("One two three. Four five six. Seven eight nine.", max_words=3, overlap_sentences=0)
    assert chunks == ["One two three.", "Four five six.", "Seven eight nine."]


def test_boilerplate_lines_removed():
    pages = ["Header\nPage one body.", "Header\nPage two body.", "Header\nPage three body."]
    assert strip_boilerplate(pages) == ["Page one body.", "Page two body.", "Page three body."]


def test_a_line_repeated_on_one_page_is_not_boilerplate():
    # pypdf often ends a line with a space, so the same line twice on one page can differ only in that
    # space. Each page must count once per line, or a table's repeated "Eligible: yes" reads as a header.
    pages = ["Header\nEligible: yes\nEligible: yes \nPage one body.", "Header\nPage two body.",
             "Header\nPage three body."]
    assert strip_boilerplate(pages) == ["Eligible: yes\nEligible: yes \nPage one body.", "Page two body.",
                                        "Page three body."]


def test_pdf_chunks_have_page_locations_and_no_running_header():
    chunks = load_pdf(CORPUS / "employee_handbook.pdf", ("all",), "Employee Handbook")
    assert {c.location for c in chunks} == {"p1", "p2", "p3"}
    assert not any("Harbourline Logistics Employee Handbook" in c.text for c in chunks)
    assert any("18 days of annual leave" in c.text for c in chunks if c.location == "p2")


def test_csv_rows_become_self_describing_chunks():
    chunks = load_csv(CORPUS / "warehouse_sla.csv", ("all",), "Warehouse service levels")
    assert len(chunks) == 5
    tuas = chunks[0]
    assert tuas.location == "row:Tuas" and tuas.kind == "table"
    assert "dock to stock hours: 24" in tuas.text


def test_csv_rows_with_the_same_key_are_all_kept(tmp_path, embedder):
    # The first column repeats (one row per quarter), so it cannot be the whole chunk id on its own.
    (tmp_path / "throughput.csv").write_text(
        "site,quarter,pallets\nTuas,Q1,1200\nTuas,Q2,1350\nJurong,Q1,900\nTuas,Q3,1410\n", encoding="utf-8")
    (tmp_path / "manifest.json").write_text(json.dumps({"throughput.csv": {"groups": ["all"]}}))
    chunks = load_csv(tmp_path / "throughput.csv", ("all",), "Throughput")
    assert len({c.chunk_id for c in chunks}) == 4
    assert [c.ref for c in chunks] == ["throughput.csv#row:Tuas"] * 2 + ["throughput.csv#row:Jurong",
                                                                          "throughput.csv#row:Tuas"]
    store = MemoryStore()
    report = ingest_folder(tmp_path, embedder, store)
    assert report.chunks == report.embedded == 4
    texts = " ".join(c.text for c in store.all_chunks())
    assert all(f"pallets: {n}" in texts for n in (1200, 1350, 900, 1410))


def test_missing_cells_are_left_out_not_written_as_none(tmp_path):
    # csv.DictReader fills a short row with None, and BigQuery returns NULL as None. Writing
    # "cap: None" would hand the model a value the table never had.

    (tmp_path / "caps.csv").write_text("site,region,cap\nTuas,SG\nJurong,SG,5\n", encoding="utf-8")
    tuas, jurong = load_csv(tmp_path / "caps.csv", ("all",), "Caps")
    assert "None" not in tuas.text and "cap" not in tuas.text
    assert "cap: 5" in jurong.text
    (row,) = rows_to_chunks([{"site": "Tuas", "cap": None}], "bq", "Caps", ("all",))
    assert row.text == "Caps. site: Tuas."


def test_a_row_with_a_blank_first_cell_is_cited_by_its_place(tmp_path):
    # It used to be cited by the first filled cell, so this row read as the site "Singapore".
    (tmp_path / "sites.csv").write_text("site,region\nTuas,Singapore\n,Singapore\n", encoding="utf-8")
    tuas, blank = load_csv(tmp_path / "sites.csv", ("all",), "Sites")
    assert tuas.location == "row:Tuas"
    assert blank.location == "row:#2" and blank.text == "Sites. region: Singapore."


def test_csv_saved_with_a_byte_order_mark(tmp_path):
    # Excel's "CSV UTF-8" writes a byte order mark first. Read as plain utf-8 it sticks to the
    # first header, so every row's text and its key column start with "\ufeffsite".
    (tmp_path / "sites.csv").write_bytes("site,region\nTuas,Singapore\n".encode("utf-8-sig"))
    (row,) = load_csv(tmp_path / "sites.csv", ("all",), "Sites")
    assert "\ufeff" not in row.text
    assert row.text == "Sites. site: Tuas; region: Singapore."


def test_csv_with_a_repeated_column_name_is_refused(tmp_path):
    # csv.DictReader keeps the last of two same named columns, so the first cost was dropped from every
    # row with nothing to say so. Padding does not make two names different to the model either.
    (tmp_path / "costs.csv").write_text("site,cost,cost\nTuas,10,12\n", encoding="utf-8")
    with pytest.raises(ValueError, match="'cost' appears more than once"):
        load_csv(tmp_path / "costs.csv", ("all",), "Costs")
    (tmp_path / "padded.csv").write_text("site,cost, cost \nTuas,10,12\n", encoding="utf-8")
    with pytest.raises(ValueError, match="'cost'"):
        load_csv(tmp_path / "padded.csv", ("all",), "Costs")
    # Blank headers (the trailing comma a spreadsheet export leaves) are not names, so are not repeats.
    (tmp_path / "trailing.csv").write_text("site,cost,,\nTuas,10,,\n", encoding="utf-8")
    (row,) = load_csv(tmp_path / "trailing.csv", ("all",), "Costs")
    assert row.text == "Costs. site: Tuas; cost: 10."


def test_a_column_whose_header_is_only_spaces_is_left_out_like_a_blank_one(tmp_path):
    # Its value used to reach the model under an empty label, "site: Tuas; : x; cost: 10".
    (tmp_path / "costs.csv").write_text("site,  ,cost\nTuas,x,10\n", encoding="utf-8")
    (row,) = load_csv(tmp_path / "costs.csv", ("all",), "Costs")
    assert row.text == "Costs. site: Tuas; cost: 10."
    (row,) = rows_to_chunks([{"site": "Tuas", " ": "x"}], "bq", "Costs", ("all",))
    assert row.text == "Costs. site: Tuas."


def test_a_csv_row_with_more_cells_than_the_header_is_refused(tmp_path):
    # An unquoted comma in "Tuas, West" pushed Singapore into cost and dropped the real cost, 100, unseen.
    (tmp_path / "costs.csv").write_text("site,region,cost\nJurong,Singapore,90\nTuas, West,Singapore,100\n",
                                        encoding="utf-8")
    with pytest.raises(ValueError, match="line 3 has 1 more cell"):
        load_csv(tmp_path / "costs.csv", ("all",), "Costs")
    # A trailing empty cell, as a spreadsheet export often writes, is not a shifted row.
    (tmp_path / "trailing.csv").write_text("site,cost\nTuas,100,\n", encoding="utf-8")
    (row,) = load_csv(tmp_path / "trailing.csv", ("all",), "Costs")
    assert row.text == "Costs. site: Tuas; cost: 100."


def test_markdown_saved_with_a_byte_order_mark(tmp_path):
    # Notepad and many Windows editors save "UTF-8" with a byte order mark. Read as plain utf-8 the
    # mark sits in front of the first "#", so the first heading is not a heading: it stays in the
    # text as "\ufeff# Leave" and the next section's body runs into it.
    (tmp_path / "leave.md").write_bytes("# Leave\n\nStaff get 20 days.\n\n# Travel\n\nBook economy.\n"
                                        .encode("utf-8-sig"))
    chunks = load_text(tmp_path / "leave.md", ("all",), "Policy")
    assert [(c.location, c.text) for c in chunks] == [("s1", "Leave. Staff get 20 days."),
                                                      ("s2", "Travel. Book economy.")]


def test_a_heading_that_ends_a_sentence_gets_no_extra_full_stop(tmp_path):
    # Short PDF lines and Markdown headings become sentences by gaining a full stop, but a question or
    # an exclamation already is one: "How do I claim?." reached the model and the offline answers.
    from docbridge.ingest.pdf import _join_lines

    assert _join_lines("Expense claims\nHow do I claim?\nAct now!\nSubmit receipts within 30 days.") == (
        "Expense claims. How do I claim? Act now! Submit receipts within 30 days.")
    (tmp_path / "faq.md").write_text("## How do I claim? ##\n\nSubmit receipts.\n\n# Leave\n\nAsk HR.\n",
                                     encoding="utf-8")
    claim, leave = load_text(tmp_path / "faq.md", ("all",), "FAQ")
    assert claim.text == "How do I claim? Submit receipts."
    assert leave.text == "Leave. Ask HR."


def test_closing_hashes_are_not_part_of_a_heading(tmp_path):
    # "## Leave ##" is the heading "Leave"; "C#" keeps its # because no space comes before it.
    (tmp_path / "notes.md").write_text("## Leave ##\n\nStaff get 20 days.\n\n# C# #\n\nUse .NET 8.\n")
    chunks = load_text(tmp_path / "notes.md", ("all",), "Notes")
    assert [c.text for c in chunks] == ["Leave. Staff get 20 days.", "C#. Use .NET 8."]


def test_an_underlined_heading_starts_a_section(tmp_path):
    # "Leave" then "=====" is a Markdown heading. It used to stay in the text, so "=====" reached the
    # chunk and the section ran into the one before it under the earlier section's citation.
    (tmp_path / "notes.md").write_text("Intro line.\n\nLeave\n=====\n\nStaff get 20 days.\n\n"
                                       "Travel\n------\n\nBook economy.\n\n---\n\nSigned HR.\n")
    chunks = load_text(tmp_path / "notes.md", ("all",), "Notes")
    assert [(c.location, c.text) for c in chunks] == [
        ("s1", "Intro line."), ("s2", "Leave. Staff get 20 days."), ("s3", "Travel. Book economy. --- Signed HR.")]


def test_a_list_item_above_a_rule_is_not_a_heading(tmp_path):
    (tmp_path / "notes.md").write_text("Steps:\n\n- Submit receipts\n---\n\nDone.\n")
    assert [c.text for c in load_text(tmp_path / "notes.md", ("all",), "Notes")] == [
        "Steps: - Submit receipts --- Done."]


def test_hidden_files_in_the_corpus_folder_are_skipped(tmp_path):
    # Copying a folder from a Mac onto a share or into a zip leaves a "._name" file of resource fork
    # bytes beside each real one. "._handbook.pdf" is not a PDF, and pypdf failing on it stopped the
    # whole ingest; a hidden ".notes.md" is an editor's, not the corpus's.
    (tmp_path / "sites.csv").write_text("site,region\nTuas,Singapore\n", encoding="utf-8")
    (tmp_path / "._sites.csv").write_bytes(b"\x00\x05\x16\x07Mac OS X")
    (tmp_path / "._handbook.pdf").write_bytes(b"\x00\x05\x16\x07\x00\x02\x00\x00Mac OS X")
    (tmp_path / ".draft.md").write_text("# Draft\n\nNot ready.\n", encoding="utf-8")
    (tmp_path / "archive.pdf").mkdir()  # a folder that happens to end in .pdf
    chunks = parse_folder(tmp_path)
    assert {c.source for c in chunks} == {"sites.csv"}


def test_manifest_sets_groups():
    chunks = parse_folder(CORPUS)
    groups = {c.source: c.groups for c in chunks}
    assert groups["compensation_guidelines.pdf"] == ("hr",)
    assert groups["incident_runbook.pdf"] == ("engineering",)
    assert groups["employee_handbook.pdf"] == ("all",)


def test_manifest_groups_written_as_one_string(tmp_path):
    # tuple("hr") is ("h", "r"): a manifest saying "groups": "hr" locked HR out of its own
    # documents, and "groups": "all" made a public file unreadable to everyone.
    import pytest

    (tmp_path / "a.md").write_text("Leave is 18 days a year.", encoding="utf-8")
    (tmp_path / "manifest.json").write_text(json.dumps({"a.md": {"groups": "hr"}}))
    assert {c.groups for c in parse_folder(tmp_path)} == {("hr",)}
    (tmp_path / "manifest.json").write_text(json.dumps({"a.md": {"groups": {"hr": True}}}))
    with pytest.raises(ValueError, match="a.md"):
        parse_folder(tmp_path)


def test_a_blank_or_padded_group_name_is_refused(tmp_path):
    # Groups match exactly, so "hr " in the manifest used to hide the file from HR without a word.
    import pytest

    (tmp_path / "a.md").write_text("Leave is 18 days a year.", encoding="utf-8")
    for bad in (["hr "], [" hr"], [""], ["all", "  "], "hr\n"):
        (tmp_path / "manifest.json").write_text(json.dumps({"a.md": {"groups": bad}}))
        with pytest.raises(ValueError, match="a.md"):
            parse_folder(tmp_path)


def test_a_malformed_manifest_entry_is_refused_by_name(tmp_path):
    import pytest

    (tmp_path / "a.md").write_text("Leave is 18 days a year.", encoding="utf-8")
    for bad in ({"a.md": ["hr"]}, {"a.md": {"groups": ["hr"], "title": ["Handbook"]}}, [{"a.md": {}}]):
        (tmp_path / "manifest.json").write_text(json.dumps(bad))
        with pytest.raises(ValueError, match="manifest.json"):
            parse_folder(tmp_path)


def test_a_misspelt_manifest_key_is_refused(tmp_path):
    # "group" for "groups" used to be ignored: the file was ingested with no groups, readable by nobody.
    import pytest

    (tmp_path / "a.md").write_text("Leave is 18 days a year.", encoding="utf-8")
    for bad in ({"group": ["all"]}, {"Groups": ["all"]}, {"groups": ["all"], "tittle": "Handbook"}):
        (tmp_path / "manifest.json").write_text(json.dumps({"a.md": bad}))
        with pytest.raises(ValueError, match="a.md.*unknown key"):
            parse_folder(tmp_path)
    (tmp_path / "manifest.json").write_text(json.dumps({"a.md": {"groups": ["all"], "title": "Handbook"}}))
    assert {(c.groups, c.title) for c in parse_folder(tmp_path)} == {(("all",), "Handbook")}


def test_sources_missing_from_manifest_are_locked_down(tmp_path):
    shutil.copy(CORPUS / "warehouse_sla.csv", tmp_path / "unlisted.csv")
    (tmp_path / "manifest.json").write_text(json.dumps({}))
    chunks = parse_folder(tmp_path)
    assert chunks and all(c.groups == () for c in chunks)



def test_a_manifest_entry_in_the_wrong_case_is_refused(tmp_path):
    # "Notes.md" in the manifest never matched the file notes.md, so the file got no groups and HR lost it.
    import pytest

    (tmp_path / "notes.md").write_text("The merit budget is 4.5 percent.", encoding="utf-8")
    (tmp_path / "manifest.json").write_text(json.dumps({"Notes.md": {"groups": ["hr"]}}))
    with pytest.raises(ValueError, match="'Notes.md' matches no file; the file is named 'notes.md'"):
        parse_folder(tmp_path)
    # A listed file, or an entry for a file that has since been deleted, is still fine.
    (tmp_path / "manifest.json").write_text(json.dumps({"notes.md": {"groups": ["hr"]}, "Old.md": {"groups": ["hr"]}}))
    assert {c.groups for c in parse_folder(tmp_path)} == {("hr",)}


def test_a_manifest_entry_matches_a_file_name_with_its_accents_written_another_way(tmp_path):
    # A Mac names a file "conge\u0301s.md" (e plus a combining accent), while a manifest typed in an editor
    # says "congés.md". They look the same but never matched, so the file got no groups and HR lost it.
    import unicodedata

    import pytest

    nfc, nfd = "congés.md", unicodedata.normalize("NFD", "congés.md")
    assert nfc != nfd
    (tmp_path / nfd).write_text("Annual leave is 18 days.", encoding="utf-8")
    (tmp_path / "manifest.json").write_text(json.dumps({nfc: {"groups": ["hr"]}}))
    chunks = parse_folder(tmp_path)
    assert chunks and {c.groups for c in chunks} == {("hr",)}
    assert {c.source for c in chunks} == {nfd}  # cited by the file's own name
    (tmp_path / "manifest.json").write_text(json.dumps({nfc: {"groups": ["hr"]}, nfd: {"groups": ["all"]}}))
    with pytest.raises(ValueError, match="listed twice"):
        parse_folder(tmp_path)


def test_ingest_is_incremental(tmp_path, embedder):
    shutil.copytree(CORPUS, tmp_path / "c")
    store = MemoryStore()
    first = ingest_folder(tmp_path / "c", embedder, store)
    assert first.embedded == first.chunks and first.skipped_unchanged == 0
    second = ingest_folder(tmp_path / "c", embedder, store)
    assert second.embedded == 0 and second.skipped_unchanged == first.chunks

    (tmp_path / "c" / "salary_bands.csv").unlink()
    third = ingest_folder(tmp_path / "c", embedder, store)
    assert third.removed == 4 and store.count() == first.chunks - 4


def test_a_new_title_in_the_manifest_is_picked_up(tmp_path, embedder):
    # The title is embedded with the text and shown in citations, so renaming a
    # source in the manifest has to re-embed its chunks, not skip them as unchanged.
    (tmp_path / "notes.md").write_text("# Leave\nStaff get eighteen days of annual leave.\n")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"notes.md": {"groups": ["all"], "title": "Old Handbook"}}))
    store = MemoryStore()
    first = ingest_folder(tmp_path, embedder, store)

    manifest.write_text(json.dumps({"notes.md": {"groups": ["all"], "title": "Staff Handbook 2026"}}))
    second = ingest_folder(tmp_path, embedder, store)
    assert second.embedded == first.chunks and second.skipped_unchanged == 0
    assert {c.title for c in store.all_chunks()} == {"Staff Handbook 2026"}


def test_narrowing_groups_in_the_manifest_revokes_access_on_reingest(tmp_path, embedder):
    # Unchanged chunks are skipped on re-ingest by content hash. The text is the same when only the
    # manifest's groups change, so the hash must cover the groups, or a file taken away from "all" kept
    # its old groups in the store and stayed readable by everyone.
    (tmp_path / "bands.md").write_text("# Salary bands\nBand seven pays between nine and eleven thousand.\n")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"bands.md": {"groups": ["all"]}}))
    store = MemoryStore()
    ingest_folder(tmp_path, embedder, store, screening=False)
    question = "What does band seven pay?"
    assert RagPipeline(store, embedder, OfflineLLM()).retrieve_only(question, [])

    manifest.write_text(json.dumps({"bands.md": {"groups": ["hr"]}}))
    report = ingest_folder(tmp_path, embedder, store, screening=False)
    assert report.embedded == report.chunks and report.skipped_unchanged == 0
    assert {c.groups for c in store.all_chunks()} == {("hr",)}
    pipeline = RagPipeline(store, embedder, OfflineLLM())
    assert pipeline.retrieve_only(question, []) == []
    assert pipeline.retrieve_only(question, ["hr"])


def test_splitting_a_comma_group_in_the_manifest_reembeds_on_reingest(tmp_path, embedder):
    # "hr,finance" written as one group name is a group nobody is in. Fixed to the two groups it meant, the
    # chunks must be re-embedded with them: if the hash joined group names with a bare comma, both spellings
    # hashed the same, the chunks were skipped as unchanged and the file stayed hidden from hr and finance.
    (tmp_path / "bands.md").write_text("# Salary bands\nBand seven pays between nine and eleven thousand.\n")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"bands.md": {"groups": ["hr,finance"]}}))
    store = MemoryStore()
    ingest_folder(tmp_path, embedder, store, screening=False)
    question = "What does band seven pay?"
    assert RagPipeline(store, embedder, OfflineLLM()).retrieve_only(question, ["hr"]) == []

    manifest.write_text(json.dumps({"bands.md": {"groups": ["hr", "finance"]}}))
    report = ingest_folder(tmp_path, embedder, store, screening=False)
    assert report.embedded == report.chunks and report.skipped_unchanged == 0
    assert {c.groups for c in store.all_chunks()} == {("hr", "finance")}
    assert RagPipeline(store, embedder, OfflineLLM()).retrieve_only(question, ["hr"])


def test_an_embedder_that_drops_a_vector_stops_ingest(tmp_path, embedder):
    # If the embedder returns fewer vectors than texts, the store used to zip them and skip the rest:
    # the report still counted every chunk as embedded, but the last one was in no index at all.
    (tmp_path / "sites.csv").write_text("site,region\nTuas,Singapore\nJurong,Singapore\n", encoding="utf-8")

    class Short:
        dim = embedder.dim

        def embed_documents(self, texts):
            return embedder.embed_documents(texts)[:-1]

    with pytest.raises(ValueError, match="1 vectors for 2 chunks"):
        ingest_folder(tmp_path, Short(), MemoryStore(), screening=False)
