"""Induction quality: shared vocabulary, retry feedback, grounding gates, completeness."""

from __future__ import annotations

from typing import Any

import pytest

from docling_graph.exceptions import ClientError
from docling_graph.templategen.induce.documents import (
    DocumentContent,
    induce_spec_from_documents,
)
from docling_graph.templategen.induce.prompts import (
    get_class_inventory_prompt,
    get_fields_prompt,
    get_gapfill_prompt,
    get_oneshot_prompt,
)
from docling_graph.templategen.spec import SpecGap
from tests.unit.templategen.test_induce import ScriptedLLM, get_field, get_model, p1, p2f, p3e

DOC = (
    "# Purchase order PO-7781\n\n"
    "Supplier: Acme Tools of Lyon.\n"
    "Status: OPEN\n"
    "The order has 2 lines in total.\n"
    "Line 1: Hammer, quantity 3.\n"
    "Line 2: Saw, quantity 1.\n"
    "Delivery is expected at the central warehouse within ten working days of the order "
    "date; partial deliveries are accepted when the supplier confirms them in writing.\n"
)


def _docs(count: int) -> list[DocumentContent]:
    return [DocumentContent(name=f"po{i}.md", text=DOC) for i in range(count)]


def _pass1() -> dict[str, Any]:
    return {
        "classes": [
            p1("Order", is_root=True, ident=("order_number", "names the order", ["PO-7781"])),
            p1("Supplier", ident=("name", "names the supplier", ["Acme Tools"])),
        ]
    }


def _pass2(**order_fields: Any) -> dict[str, Any]:
    return {
        "classes": [
            {
                "class_name": "Order",
                "fields": [p2f("status", examples=["OPEN"]), *order_fields.get("extra", [])],
            },
            {"class_name": "Supplier", "fields": [p2f("city", examples=["Lyon"])]},
        ]
    }


def _pass3() -> dict[str, Any]:
    return {"edges": [p3e("Order", "supplier", "Supplier", label="ISSUED_TO")]}


# ------------------------------------------------------------- vocabulary


def test_later_units_are_shown_the_names_already_induced():
    llm = ScriptedLLM({"pass1": [_pass1()] * 3, "pass2": [_pass2()] * 3, "pass3": [_pass3()] * 3})

    induce_spec_from_documents(_docs(3), llm, workers=4)

    pass1_users = [call["prompt"]["user"] for call in llm.calls_for("pass1")]
    assert "SCHEMA SO FAR" not in pass1_users[0]  # the seed unit has nothing to reuse
    for user in pass1_users[1:]:
        assert "SCHEMA SO FAR" in user
        assert "- Order (entity; identity: order_number) fields: status" in user
        assert "- Supplier (entity; identity: name) fields: city" in user
    # The fields pass names the fields other documents already use.
    pass2_users = [call["prompt"]["user"] for call in llm.calls_for("pass2")]
    assert "fields other documents use" not in pass2_users[0]
    assert "[fields other documents use: status]" in pass2_users[1]


def test_first_unit_runs_alone_to_seed_the_vocabulary():
    llm = ScriptedLLM({"pass1": [_pass1()] * 3, "pass2": [_pass2()] * 3, "pass3": [_pass3()] * 3})

    induce_spec_from_documents(_docs(3), llm, workers=4)

    # The whole first unit (3 passes) completes before any other unit starts.
    assert all("po0.md" in call["context"] for call in llm.calls[:3])


def test_vocabulary_sharing_can_be_disabled():
    llm = ScriptedLLM({"pass1": [_pass1()] * 2, "pass2": [_pass2()] * 2, "pass3": [_pass3()] * 2})

    induce_spec_from_documents(_docs(2), llm, share_vocabulary=False)

    assert not any("SCHEMA SO FAR" in call["prompt"]["user"] for call in llm.calls)


def test_a_failed_first_unit_does_not_end_the_run():
    class FirstFails(ScriptedLLM):
        def __call__(self, *, prompt: dict[str, str], schema_json: str, context: str) -> Any:
            if "po0.md" in context:
                raise ClientError("invalid JSON from model")
            return super().__call__(prompt=prompt, schema_json=schema_json, context=context)

    llm = FirstFails({"pass1": [_pass1()] * 2, "pass2": [_pass2()] * 2, "pass3": [_pass3()] * 2})

    spec, report = induce_spec_from_documents(_docs(3), llm)

    assert spec.root == "Order"
    assert list(report.failed_units) == ["po0.md"]


# ---------------------------------------------------------------- prompts


def test_window_units_are_told_they_are_an_excerpt():
    prompt = get_class_inventory_prompt(
        "text", doc_name="d", max_models=5, window_index=1, window_count=4
    )
    assert "part 2 of 4 of one longer document" in prompt["user"]
    whole = get_oneshot_prompt("text", doc_name="d", max_models=5)
    assert "longer document" not in whole["user"]


def test_description_guidance_no_longer_invites_look_for_parroting():
    for prompt in (
        get_class_inventory_prompt("t", doc_name="d", max_models=5),
        get_oneshot_prompt("t", doc_name="d", max_models=5),
        get_fields_prompt("t", doc_name="d", classes=[("Order", "")]),
    ):
        text = prompt["system"] + prompt["user"]
        assert "LOOK-FOR" not in text and "LOOK FOR" not in text
        assert 'Never begin with "Look for"' in text


def test_gapfill_is_not_told_to_quote_a_document_it_cannot_see():
    prompt = get_gapfill_prompt(
        "schema", [SpecGap(model="Order", field="status", kind="missing_examples")]
    )
    assert "MUST be a verbatim substring" not in prompt["system"]
    assert "format hints, not facts" in prompt["system"]
    # Induction passes, which do see the document, keep the rule.
    assert (
        "MUST be a verbatim substring"
        in get_oneshot_prompt("t", doc_name="d", max_models=5)["system"]
    )


# ----------------------------------------------------------- retry feedback


def test_retry_tells_the_model_what_was_wrong():
    class FlakyPass1(ScriptedLLM):
        def __init__(self, script: dict[str, list[Any]]) -> None:
            super().__init__(script)
            self.failed = False

        def __call__(self, *, prompt: dict[str, str], schema_json: str, context: str) -> Any:
            if "pass1" in context and not self.failed:
                self.failed = True
                self.calls.append(
                    {"prompt": prompt, "schema_json": schema_json, "context": context}
                )
                return {"wrong": []}
            return super().__call__(prompt=prompt, schema_json=schema_json, context=context)

    llm = FlakyPass1({"pass1": [_pass1()], "pass2": [_pass2()], "pass3": [_pass3()]})

    _spec, report = induce_spec_from_documents(_docs(1), llm)

    first, second = llm.calls_for("pass1")
    assert "previous answer" not in first["prompt"]["user"]
    assert "Your previous answer had no 'classes' list" in second["prompt"]["user"]
    assert second["prompt"]["user"].startswith(first["prompt"]["user"])
    assert report.documents[0].retries == 1


# ------------------------------------------------------------------- gates


def test_enum_members_the_document_never_prints_are_dropped():
    extra = [p2f("priority", "enum:Priority", enum_members=["OPEN", "Unobtainium"])]
    llm = ScriptedLLM({"pass1": [_pass1()], "pass2": [_pass2(extra=extra)], "pass3": [_pass3()]})

    spec, report = induce_spec_from_documents(_docs(1), llm)

    enum = next(e for e in spec.enums if e.name == "Priority")
    assert enum.members == ["OPEN"]
    assert report.documents[0].enum_members_dropped_by_gate == 1


def test_enum_with_no_printed_member_becomes_a_plain_string():
    extra = [p2f("grade", "enum:Grade", enum_members=["Platinum", "Unobtainium"])]
    llm = ScriptedLLM({"pass1": [_pass1()], "pass2": [_pass2(extra=extra)], "pass3": [_pass3()]})

    spec, _report = induce_spec_from_documents(_docs(1), llm)

    assert not any(e.name == "Grade" for e in spec.enums)
    assert get_field(spec, "Order", "grade").type == "str"


def test_invented_class_quote_cannot_justify_a_cardinality_bound():
    pass1 = _pass1()
    pass1["classes"].append(
        p1(
            "OrderLine",
            ident=("label", "", ["Line 1"]),
            max_count=2,
            quotes=["The order is limited to 2 order lines"],  # not in the document
        )
    )
    llm = ScriptedLLM({"pass1": [pass1], "pass2": [_pass2()], "pass3": [_pass3()]})

    spec, report = induce_spec_from_documents(_docs(1), llm)

    assert report.documents[0].quotes_dropped_by_gate == 1
    assert "OrderLine" in report.documents[0].cardinality_bounds_dropped
    assert get_model(spec, "OrderLine").max_instances is None


def test_identity_description_says_where_it_is_printed_not_why_it_was_chosen():
    extra = [p2f("order_number", description="Printed after 'Purchase order' in the title.")]
    llm = ScriptedLLM({"pass1": [_pass1()], "pass2": [_pass2(extra=extra)], "pass3": [_pass3()]})

    spec, _report = induce_spec_from_documents(_docs(1), llm)

    assert "Printed after 'Purchase order'" in get_field(spec, "Order", "order_number").description
    assert "names the order" not in get_field(spec, "Order", "order_number").description


def test_induced_edges_carry_their_description():
    edge = p3e("Order", "supplier", "Supplier", label="ISSUED_TO")
    edge["description"] = "The supplier named after 'Supplier:' at the top of the order."
    llm = ScriptedLLM({"pass1": [_pass1()], "pass2": [_pass2()], "pass3": [{"edges": [edge]}]})

    spec, _report = induce_spec_from_documents(_docs(1), llm)

    assert get_field(spec, "Order", "supplier").description.startswith("The supplier named after")


# ------------------------------------------------------------ completeness


def test_classes_skipped_by_the_fields_pass_are_asked_for_again():
    partial = {"classes": [{"class_name": "Order", "fields": [p2f("status", examples=["OPEN"])]}]}
    retry = {"classes": [{"class_name": "Supplier", "fields": [p2f("city", examples=["Lyon"])]}]}
    llm = ScriptedLLM({"pass1": [_pass1()], "pass2": [partial, retry], "pass3": [_pass3()]})

    spec, report = induce_spec_from_documents(_docs(1), llm)

    assert report.documents[0].pass2_classes_reasked == ["Supplier"]
    assert get_field(spec, "Supplier", "city").examples == ["Lyon"]
    reask = llm.calls_for("pass2")[1]["prompt"]["user"]
    assert "- Supplier" in reask and "- Order" not in reask


def test_a_complete_fields_pass_is_not_asked_again():
    llm = ScriptedLLM({"pass1": [_pass1()], "pass2": [_pass2()], "pass3": [_pass3()]})

    _spec, report = induce_spec_from_documents(_docs(1), llm)

    assert report.documents[0].pass2_classes_reasked == []
    assert len(llm.calls_for("pass2")) == 1


@pytest.mark.parametrize("strategy", ["one-shot"])
def test_one_shot_units_share_vocabulary_too(strategy: str):
    payload = {
        "classes": [
            {
                **p1("Order", is_root=True, ident=("order_number", "", ["PO-7781"])),
                "fields": [p2f("status", examples=["OPEN"])],
                "edges": [],
            }
        ]
    }
    llm = ScriptedLLM({"oneshot": [payload] * 2})

    induce_spec_from_documents(_docs(2), llm, strategy=strategy)

    second = llm.calls_for("oneshot")[1]["prompt"]["user"]
    assert "- Order (entity; identity: order_number) fields: status" in second
