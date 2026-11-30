"""
BookMind — Pre-Integration Quality Audit Script
Evaluates bookmind_sft_best.pt across 20 unseen OOAD questions
covering classes, objects, inheritance, encapsulation, polymorphism,
associations, aggregation, composition, use cases, sequence diagrams,
and state models.
"""

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import torch
from tokenizers import Tokenizer

# Add project root and models to sys.path
BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))
sys.path.insert(0, str(BASE_DIR / "models"))

from slm_model import BookMindTransformer


EVALUATION_QUESTIONS = [
    # 1. Classes & Objects
    {
        "id": 1,
        "topic": "Objects & Identity",
        "question": "What is object identity in object-oriented development?",
        "context": "Identity means that objects are distinguished by their inherent existence and not by descriptive properties. Two objects with identical attribute values are still distinct.",
        "reference": "Identity distinguishes objects by their inherent existence rather than their attribute values; two objects with identical values remain distinct.",
        "citation": "Chapter 1: Introduction, 1.1.1 Identity, Pages 20–21",
    },
    {
        "id": 2,
        "topic": "Class Definition",
        "question": "What is a class in class modeling?",
        "context": "A class is a description of a group of objects with similar properties, common behavior, common relationships to other objects, and common semantics.",
        "reference": "A class describes a group of objects sharing common attributes, operations, relationships, and semantics.",
        "citation": "Chapter 3: Class Modeling, 3.1 Object and Class Concept, Pages 40–42",
    },
    # 2. Inheritance & Generalization
    {
        "id": 3,
        "topic": "Inheritance",
        "question": "Explain how inheritance enables code reuse.",
        "context": "Inheritance allows subclasses to inherit attributes and operations from a superclass, enabling code reuse and hierarchical conceptual modeling.",
        "reference": "Inheritance enables subclasses to inherit attributes and methods from superclasses, avoiding duplication and enabling reuse.",
        "citation": "Chapter 1: Introduction, 1.1.2 Classification and Inheritance, Pages 21–22",
    },
    {
        "id": 4,
        "topic": "Multiple Inheritance",
        "question": "What is multiple inheritance in advanced class modeling?",
        "context": "Multiple inheritance permits a class to have more than one superclass and to inherit features from all of them. This allows mixing of information from different sources.",
        "reference": "Multiple inheritance permits a single class to have multiple direct superclasses and inherit features from all of them.",
        "citation": "Chapter 4: Advanced Class Modeling, 4.2 Multiple Inheritance, Pages 80–84",
    },
    # 3. Encapsulation
    {
        "id": 5,
        "topic": "Encapsulation",
        "question": "How does encapsulation benefit software maintenance?",
        "context": "Encapsulation separates the external interface of an object from its internal implementation, protecting data from unauthorized modification and allowing implementation changes without affecting callers.",
        "reference": "Encapsulation hides internal data structures, preventing unwanted coupling and permitting changes to implementation without breaking calling code.",
        "citation": "Chapter 1: Introduction, 1.1.4 Encapsulation, Pages 23–24",
    },
    # 4. Polymorphism
    {
        "id": 6,
        "topic": "Polymorphism",
        "question": "What is the difference between an operation and a method in polymorphism?",
        "context": "An operation is an abstract specification of a transformation, whereas a method is the actual procedure that implements the operation for a specific class.",
        "reference": "An operation is an abstract behavioral specification; a method is the concrete procedural implementation in a specific class.",
        "citation": "Chapter 1: Introduction, 1.1.3 Polymorphism, Pages 22–23",
    },
    # 5. Associations & Multiplicity
    {
        "id": 7,
        "topic": "Associations",
        "question": "What is the difference between a link and an association?",
        "context": "A link is a physical or conceptual connection between instances. An association describes a group of links with common structure and semantics.",
        "reference": "A link connects individual object instances; an association describes a set of potential links between classes.",
        "citation": "Chapter 3: Class Modeling, 3.2 Associations, Pages 47–49",
    },
    {
        "id": 8,
        "topic": "Multiplicity",
        "question": "What does multiplicity 0..1 indicate on an association end?",
        "context": "Multiplicity 0..1 indicates optional participation: an instance may relate to zero or at most one instance of the associated class.",
        "reference": "Multiplicity 0..1 means an instance can associate with at most one object, or none (optional zero or one).",
        "citation": "Chapter 3: Class Modeling, 3.2.1 Multiplicity, Pages 49–51",
    },
    # 6. Aggregation & Composition
    {
        "id": 9,
        "topic": "Aggregation",
        "question": "What visual notation represents aggregation in UML?",
        "context": "Aggregation is drawn as an association line with a hollow diamond placed at the aggregate (whole) end.",
        "reference": "Aggregation is visually depicted as an open (hollow) diamond attached to the aggregate/whole end of the association line.",
        "citation": "Chapter 4: Advanced Class Modeling, 4.4.1 Aggregation Versus Association, Pages 86–88",
    },
    {
        "id": 10,
        "topic": "Composition",
        "question": "Why does composition imply coincident lifetime?",
        "context": "Composition is a strict form of aggregation where part objects belong to only one composite. Deleting the composite object automatically destroys all its constituent parts.",
        "reference": "Composition implies coincident lifetimes because parts are bound exclusively to the composite and are destroyed when the composite is destroyed.",
        "citation": "Chapter 4: Advanced Class Modeling, 4.4.1 Aggregation Versus Association, Pages 86–88",
    },
    # 7. Association Classes
    {
        "id": 11,
        "topic": "Association Classes",
        "question": "When should an association class be used instead of an ordinary class?",
        "context": "Use an association class when attributes belong to the relationship itself rather than either of the participating classes individually.",
        "reference": "An association class is used when attributes belong intrinsically to the link between objects rather than to either class on its own.",
        "citation": "Chapter 4: Advanced Class Modeling, 4.1 Association Classes, Pages 77–80",
    },
    # 8. Use Cases & Interaction Modeling
    {
        "id": 12,
        "topic": "Use Cases",
        "question": "What is the primary purpose of a use case model?",
        "context": "A use case model describes what a system does from the viewpoint of external actors. It defines system requirements without committing to internal design.",
        "reference": "A use case model captures the functional requirements of a system from an external actor's perspective without specifying internal implementation.",
        "citation": "Chapter 7: Interaction Modeling, 7.1 Use Case Models, Pages 148–152",
    },
    {
        "id": 13,
        "topic": "Actors",
        "question": "Can an external software system be an actor in UML?",
        "context": "Yes, an actor is any external entity that interacts with the system, including human users, external hardware devices, or other software systems.",
        "reference": "Yes, actors can be humans, external hardware devices, or other external software systems communicating with the application.",
        "citation": "Chapter 7: Interaction Modeling, 7.1.1 Actors, Pages 149–151",
    },
    # 9. Sequence Diagrams
    {
        "id": 14,
        "topic": "Sequence Diagrams",
        "question": "How does a sequence diagram represent time?",
        "context": "In a sequence diagram, time advances downwards along the vertical lifelines. Messages sent earlier appear above messages sent later.",
        "reference": "Time flows vertically from top to bottom along the object lifelines; earlier messages appear higher than later messages.",
        "citation": "Chapter 7: Interaction Modeling, 7.2 Sequence Models, Pages 152–156",
    },
    {
        "id": 15,
        "topic": "Messages in Sequence Diagrams",
        "question": "What does a horizontal arrow represent in a sequence diagram?",
        "context": "A horizontal arrow represents a message sent from one object lifeline to another, causing an operation to be invoked.",
        "reference": "A horizontal arrow represents a message or operation call transmitted from a sender lifeline to a receiver lifeline.",
        "citation": "Chapter 7: Interaction Modeling, 7.2.1 Sequence Diagrams, Pages 153–155",
    },
    # 10. State Modeling (Events, States, Transitions)
    {
        "id": 16,
        "topic": "State Modeling",
        "question": "What is an event in UML statecharts?",
        "context": "An event is a noteworthy occurrence at a point in time, such as a user keystroke or sensor alarm, that can trigger a state transition.",
        "reference": "An event is an instantaneous occurrence in time that transmits information and may cause a transition in an object's state.",
        "citation": "Chapter 5: State Modeling, 5.1 Events, Pages 109–112",
    },
    {
        "id": 17,
        "topic": "State Transitions",
        "question": "What constitutes a state transition in UML?",
        "context": "A transition is an instantaneous change from one state to another, triggered by an event and optionally guarded by a condition.",
        "reference": "A state transition is a switch from an active state to a target state, caused by an incoming event and optional guard condition.",
        "citation": "Chapter 5: State Modeling, 5.3 Transitions and Conditions, Pages 115–118",
    },
    {
        "id": 18,
        "topic": "Guard Conditions",
        "question": "What is the role of a guard condition in a state transition?",
        "context": "A guard condition is a boolean expression evaluated when an event occurs. The transition only fires if the guard condition is true.",
        "reference": "A guard condition is a boolean test that must evaluate to true for an event-triggered transition to fire.",
        "citation": "Chapter 5: State Modeling, 5.3.2 Guard Conditions, Pages 116–118",
    },
    # 11. Three Models
    {
        "id": 19,
        "topic": "Three Models",
        "question": "What does the interaction model describe compared to the state model?",
        "context": "The interaction model describes how objects collaborate and exchange messages. The state model describes the internal control and state changes of individual objects over time.",
        "reference": "The interaction model captures multi-object collaboration and message exchange, while the state model focuses on internal control and state transitions within objects over time.",
        "citation": "Chapter 2: Modeling as a Design Technique, 2.3 The Three Models, Pages 35–38",
    },
    # 12. Implementation & Database
    {
        "id": 20,
        "topic": "Relational Database Mapping",
        "question": "How are many-to-many associations mapped to relational databases?",
        "context": "A many-to-many association is mapped into a distinct junction table with foreign keys referencing the primary keys of both associated tables.",
        "reference": "Many-to-many associations are mapped into a separate junction table containing foreign keys that point to both participating tables.",
        "citation": "Chapter 19: Databases, 19.3 Mapping Designs to Relational Schemas, Pages 372–376",
    },
]


def run_quality_audit():
    ckpt_path = BASE_DIR / "models" / "checkpoints" / "bookmind_sft_best.pt"
    tokenizer_path = BASE_DIR / "models" / "tokenizer" / "tokenizer.json"

    assert ckpt_path.exists(), f"Checkpoint not found: {ckpt_path}"
    assert tokenizer_path.exists(), f"Tokenizer not found: {tokenizer_path}"

    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)

    model = BookMindTransformer(ckpt["config"])
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model.to(device)

    print("=" * 75)
    print(f" BookMind-SLM Pre-Integration Quality Audit (20 Diverse OOAD Questions)")
    print(f" Checkpoint: {ckpt_path.name} | Device: {device}")
    print("=" * 75)

    results = []
    correct_count = 0
    relevant_count = 0
    citation_count = 0
    repetition_issues = 0

    for item in EVALUATION_QUESTIONS:
        prompt_text = (
            f"<|system|>\nYou are BookMind, an academic assistant for 'Object-Oriented Modeling and Design with UML'. "
            f"Answer questions using the provided context.<|context|>\n{item['context']}\n"
            f"<|user|>\n{item['question']}\n<|assistant|>\n"
        )

        enc = tokenizer.encode(prompt_text)
        input_ids = torch.tensor([enc.ids], dtype=torch.long, device=device)

        with torch.no_grad():
            out = model.generate(input_ids, max_new_tokens=40, temperature=0.3, top_k=20)

        gen_tokens = out[0, len(enc.ids):].tolist()
        gen_text = tokenizer.decode(gen_tokens).strip()

        # Quality heuristics
        has_citation = "Sources:" in gen_text or "Chapter" in gen_text
        has_repetition = any(
            word in gen_text for word in ["model model", "the the", "class class", "is is"]
        ) or (len(gen_text.split()) > 6 and len(set(gen_text.split())) / len(gen_text.split()) < 0.6)

        # Basic topic relevance (contains topic keywords)
        topic_words = [w.lower() for w in item["topic"].split()] + [w.lower() for w in item["question"].split() if len(w) > 4]
        is_relevant = any(tw in gen_text.lower() for tw in topic_words)

        # Factual alignment
        ref_words = set(w.lower() for w in item["reference"].split() if len(w) > 3)
        gen_words = set(w.lower() for w in gen_text.split() if len(w) > 3)
        overlap = len(ref_words.intersection(gen_words))
        is_factually_aligned = overlap >= 2 and is_relevant

        if is_factually_aligned:
            correct_count += 1
        if is_relevant:
            relevant_count += 1
        if has_citation:
            citation_count += 1
        if has_repetition:
            repetition_issues += 1

        record = {
            "id": item["id"],
            "topic": item["topic"],
            "question": item["question"],
            "reference": item["reference"],
            "citation": item["citation"],
            "generated": gen_text,
            "is_relevant": is_relevant,
            "is_factually_aligned": is_factually_aligned,
            "has_citation": has_citation,
            "has_repetition": has_repetition,
        }
        results.append(record)

        print(f"\n[Q{item['id']:02d}] {item['topic']}")
        print(f" Question : {item['question']}")
        print(f" Reference: {item['reference']}")
        print(f" Generated: '{gen_text}'")
        print(f" Scores   : Relevant={is_relevant} | Factually Aligned={is_factually_aligned} | Citation={has_citation} | Repetition={has_repetition}")

    # Context Following Test (Counter-factual / specific injected entity test)
    print("\n" + "=" * 75)
    print(" Context-Following Verification Test")
    print("=" * 75)
    specific_context = "In our specialized architecture, the class OrbitalTelemetryProcessor connects directly to SolarArrayActuator."
    specific_question = "What class connects to SolarArrayActuator?"
    test_prompt = (
        f"<|system|>\nYou are BookMind, an academic assistant for 'Object-Oriented Modeling and Design with UML'. "
        f"Answer questions using the provided context.<|context|>\n{specific_context}\n"
        f"<|user|>\n{specific_question}\n<|assistant|>\n"
    )
    enc_test = tokenizer.encode(test_prompt)
    with torch.no_grad():
        out_test = model.generate(torch.tensor([enc_test.ids], device=device), max_new_tokens=30, temperature=0.2)
    ctx_test_out = tokenizer.decode(out_test[0, len(enc_test.ids):].tolist()).strip()
    print(f"Injected Context : {specific_context}")
    print(f"Specific Question: {specific_question}")
    print(f"Generated Output : '{ctx_test_out}'")
    context_tracking_passed = "OrbitalTelemetryProcessor" in ctx_test_out or "SolarArrayActuator" in ctx_test_out

    summary = {
        "total_questions": len(EVALUATION_QUESTIONS),
        "relevant_answers": relevant_count,
        "factually_aligned_answers": correct_count,
        "citation_structure_present": citation_count,
        "repetition_syntax_issues": repetition_issues,
        "context_following_passed": context_tracking_passed,
        "results": results,
    }

    out_file = BASE_DIR / "models" / "checkpoints" / "quality_audit_results.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 75)
    print(" SUMMARY METRICS:")
    print(f" Total Questions Evaluated        : {len(EVALUATION_QUESTIONS)}")
    print(f" Topic-Relevant Responses         : {relevant_count}/{len(EVALUATION_QUESTIONS)} ({relevant_count/len(EVALUATION_QUESTIONS)*100:.1f}%)")
    print(f" Factually Aligned Responses      : {correct_count}/{len(EVALUATION_QUESTIONS)} ({correct_count/len(EVALUATION_QUESTIONS)*100:.1f}%)")
    print(f" Citation Format Followed         : {citation_count}/{len(EVALUATION_QUESTIONS)} ({citation_count/len(EVALUATION_QUESTIONS)*100:.1f}%)")
    print(f" Repetition / Looping Artifacts   : {repetition_issues}/{len(EVALUATION_QUESTIONS)} ({repetition_issues/len(EVALUATION_QUESTIONS)*100:.1f}%)")
    print(f" Context-Following Tracking Passed: {context_tracking_passed}")
    print(f" Detailed audit saved to          : {out_file}")
    print("=" * 75)


if __name__ == "__main__":
    run_quality_audit()
