"""
BookMind — Phase 5.1 Comparative Quality Evaluation
Evaluates:
  1. bookmind_sft_best.pt (v1 baseline)
  2. bookmind_sft_v2_best.pt (v2, rep_penalty=1.0)
  3. bookmind_sft_v2_best.pt (v2, rep_penalty=1.2)
Across 25 diverse unseen OOAD questions covering:
  - Classes & Objects
  - Inheritance & Generalization
  - Polymorphism & Dynamic Dispatch
  - Encapsulation & Information Hiding
  - Associations, Links & Multiplicity
  - Aggregation vs Composition
  - Use Cases & Actors
  - Sequence Diagrams & Lifelines
  - State Models, Events & Transitions
  - Architecture & Database Mapping
  - Context-Dependent Information Extraction
"""

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import torch
from tokenizers import Tokenizer

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))
sys.path.insert(0, str(BASE_DIR / "models"))

from slm_model import BookMindTransformer

EVAL_QUESTIONS_V2 = [
    # 1. Classes & Objects
    {
        "id": 1,
        "topic": "Object Identity",
        "question": "What is object identity according to object-oriented principles?",
        "context": "Identity means that objects are distinguished by their inherent existence and not by descriptive properties. Two objects with identical attribute values are still distinct individual objects.",
        "reference": "Identity distinguishes objects by their inherent existence rather than attribute values; two objects with identical values remain distinct.",
        "citation": "Chapter 1: Introduction, 1.1.1 Identity, Pages 20–21",
    },
    {
        "id": 2,
        "topic": "Class Definition",
        "question": "How does UML define a class?",
        "context": "A class is a description of a group of objects with similar properties, common behavior, common relationships to other objects, and common semantics.",
        "reference": "A class describes a group of objects sharing common attributes, operations, relationships, and semantics.",
        "citation": "Chapter 3: Class Modeling, 3.1 Object and Class Concept, Pages 40–42",
    },
    # 2. Inheritance & Generalization
    {
        "id": 3,
        "topic": "Inheritance & Code Reuse",
        "question": "How does inheritance facilitate code reuse in OO systems?",
        "context": "Inheritance allows subclasses to inherit attributes and operations from a superclass, enabling code reuse and hierarchical conceptual modeling without duplicating code.",
        "reference": "Inheritance allows subclasses to inherit features from superclasses, avoiding duplication and enabling reuse.",
        "citation": "Chapter 1: Introduction, 1.1.2 Classification and Inheritance, Pages 21–22",
    },
    {
        "id": 4,
        "topic": "Multiple Inheritance",
        "question": "What is multiple inheritance and what problem can it introduce?",
        "context": "Multiple inheritance permits a class to have more than one superclass and inherit features from all of them. It can introduce conflicts when features with the same name are inherited from multiple paths.",
        "reference": "Multiple inheritance permits a class to inherit from multiple superclasses, which can introduce naming conflicts or duplicate inheritance paths.",
        "citation": "Chapter 4: Advanced Class Modeling, 4.2 Multiple Inheritance, Pages 80–84",
    },
    # 3. Polymorphism & Dynamic Dispatch
    {
        "id": 5,
        "topic": "Polymorphism",
        "question": "What does polymorphism mean in object-oriented programming?",
        "context": "Polymorphism means that the same operation may behave differently on different classes. An operation is an abstract declaration, while a method is the specific implementation.",
        "reference": "Polymorphism means the same operation has different implementations (methods) across different classes.",
        "citation": "Chapter 1: Introduction, 1.1.3 Polymorphism, Pages 22–24",
    },
    {
        "id": 6,
        "topic": "Operation vs Method",
        "question": "What is the distinction between an operation and a method in UML?",
        "context": "An operation is a declaration of a service offered by a class, specifying name and parameters. A method is the actual executable implementation of an operation for a class.",
        "reference": "An operation is the abstract service declaration, whereas a method is the specific executable procedural code implementing it.",
        "citation": "Chapter 3: Class Modeling, 3.2.3 Operations and Methods, Pages 44–46",
    },
    # 4. Encapsulation & Information Hiding
    {
        "id": 7,
        "topic": "Encapsulation",
        "question": "Why is encapsulation essential in object-oriented design?",
        "context": "Encapsulation separates the external specification of an object from its internal implementation. This hides implementation details and shields clients from internal changes.",
        "reference": "Encapsulation hides internal data and implementation details behind a clean public interface, reducing coupling.",
        "citation": "Chapter 1: Introduction, 1.1.4 Encapsulation, Pages 24–25",
    },
    {
        "id": 8,
        "topic": "Visibility",
        "question": "What are the three common visibility levels in UML class modeling?",
        "context": "Visibility levels include public (+), protected (#), and private (-). Public features are accessible by any client, protected features by subclasses, and private features only within the class.",
        "reference": "The three common UML visibility levels are public (+), protected (#), and private (-).",
        "citation": "Chapter 4: Advanced Class Modeling, 4.1.3 Visibility, Pages 75–77",
    },
    # 5. Associations & Multiplicity
    {
        "id": 9,
        "topic": "Association Definition",
        "question": "What is an association in UML class modeling?",
        "context": "An association describes a group of links with common structure and semantics. A link is a physical or conceptual connection between instances.",
        "reference": "An association is a description of a set of links between object instances.",
        "citation": "Chapter 3: Class Modeling, 3.3 Link and Association Concepts, Pages 47–50",
    },
    {
        "id": 10,
        "topic": "Association Class",
        "question": "When should an association class be used instead of a standard association?",
        "context": "An association class is used when attributes belong genuinely to the link between objects rather than to any single participating object independently.",
        "reference": "An association class is used when attributes or operations pertain to the link connecting objects rather than individual objects.",
        "citation": "Chapter 3: Class Modeling, 3.3.4 Association Classes, Pages 53–56",
    },
    # 6. Aggregation vs Composition
    {
        "id": 11,
        "topic": "Aggregation vs Composition",
        "question": "How does composition differ from aggregation in UML?",
        "context": "Composition is a strict form of aggregation with coincident lifetime: parts cannot exist independently of the composite. In shared aggregation, parts can exist independently.",
        "reference": "Composition implies strict ownership and coincident lifetime where parts die with the whole; aggregation represents a weaker, shared whole-part relationship.",
        "citation": "Chapter 4: Advanced Class Modeling, 4.1.1 Aggregation, Pages 72–75",
    },
    {
        "id": 12,
        "topic": "Composition Notation",
        "question": "How is composition visually represented in UML class diagrams?",
        "context": "Composition is represented by a filled solid black diamond at the composite whole end of the association line, while aggregation uses an open hollow diamond.",
        "reference": "Composition is denoted by a solid black filled diamond on the whole end; aggregation uses an open hollow diamond.",
        "citation": "Chapter 4: Advanced Class Modeling, 4.1.1 Aggregation, Pages 72–75",
    },
    # 7. Use Cases & Requirements
    {
        "id": 13,
        "topic": "Use Case Concept",
        "question": "What is a use case and who interacts with it?",
        "context": "A use case describes a sequence of actions that a system performs that yields an observable result of value to an actor. An actor is an external entity that interacts with the system.",
        "reference": "A use case defines a sequence of interactions yielding value to an external actor.",
        "citation": "Chapter 8: Use Case Models, 8.1 Actors and Use Cases, Pages 147–152",
    },
    {
        "id": 14,
        "topic": "Include vs Extend",
        "question": "What is the difference between include and extend relationships in use cases?",
        "context": "The include relationship unconditionally embeds shared common behavior from another use case. The extend relationship conditionally adds optional behavior under specific extension points.",
        "reference": "Include unconditionally factors out common behavior; extend adds optional or conditional behavior at designated extension points.",
        "citation": "Chapter 8: Use Case Models, 8.3 Use Case Relationships, Pages 155–160",
    },
    # 8. Sequence Diagrams & Interaction
    {
        "id": 15,
        "topic": "Sequence Diagram Purpose",
        "question": "What is the primary purpose of a sequence diagram?",
        "context": "A sequence diagram models the temporal order of messages passed between object lifelines to realize a specific scenario or use case interaction.",
        "reference": "Sequence diagrams model interactions between objects arranged in strict chronological time sequence.",
        "citation": "Chapter 7: Interaction Modeling, 7.1 Sequence Models, Pages 130–135",
    },
    {
        "id": 16,
        "topic": "Lifeline and Activation",
        "question": "What does a lifeline and an activation bar represent in sequence diagrams?",
        "context": "A lifeline represents the existence of an object over time as a vertical dashed line. An activation bar (thin rectangle) indicates the period during which the object performs an action.",
        "reference": "A lifeline shows an object's existence over time, while an activation bar shows when it is actively executing an operation.",
        "citation": "Chapter 7: Interaction Modeling, 7.1.1 Lifelines and Messages, Pages 132–134",
    },
    # 9. State Modeling & Dynamics
    {
        "id": 17,
        "topic": "State Definition",
        "question": "What is a state in state machine modeling?",
        "context": "A state is an abstraction of the values and links of an object that satisfies a condition or waits for an event. It characterizes an object's response to incoming events.",
        "reference": "A state abstracts an object's condition or attribute values over a duration, dictating how it handles events.",
        "citation": "Chapter 5: State Modeling, 5.1 Events, States, and Transitions, Pages 90–94",
    },
    {
        "id": 18,
        "topic": "Event vs State",
        "question": "How do events and states differ conceptually in dynamic models?",
        "context": "An event occurs at a discrete instantaneous point in time with no duration. In contrast, a state has duration and models an object over a period of time.",
        "reference": "An event is an instantaneous occurrence at a point in time; a state persists over a duration.",
        "citation": "Chapter 5: State Modeling, 5.1.1 Events and States, Pages 91–93",
    },
    {
        "id": 19,
        "topic": "Guard Condition",
        "question": "What is a guard condition in a state transition?",
        "context": "A guard condition is a boolean expression evaluated when an event triggers. If true, the transition fires; if false, the event is ignored or handled elsewhere.",
        "reference": "A guard condition is a boolean check that must evaluate to true for an event to fire a transition.",
        "citation": "Chapter 5: State Modeling, 5.2 Transitions and Conditions, Pages 95–98",
    },
    # 10. Design & Database Mapping
    {
        "id": 20,
        "topic": "System Design Architecture",
        "question": "What key architectural decisions are made during system design?",
        "context": "System design establishes basic architectural strategy: decomposing into subsystems, organizing into layers and partitions, choosing concurrency, and allocating resources.",
        "reference": "System design determines high-level subsystem decomposition, concurrency, layering, data storage, and resource allocation.",
        "citation": "Chapter 12: System Design, 12.1 Overview of System Design, Pages 240–245",
    },
    {
        "id": 21,
        "topic": "Mapping Classes to Relational Tables",
        "question": "How is a UML class mapped to a relational database schema?",
        "context": "Each class typically maps to a relational table, attributes become columns, object identifiers become primary keys, and associations map to foreign keys or junction tables.",
        "reference": "Classes map to tables, attributes map to columns, object identity maps to primary keys, and associations map to foreign keys.",
        "citation": "Chapter 19: Database Design, 19.2 Mapping Classes to Tables, Pages 380–385",
    },
    # 11. Context-Dependent Extraction (Testing Context Following)
    {
        "id": 22,
        "topic": "Context Extraction: Specialized Subsystem",
        "question": "Which subsystem is responsible for hardware telemetry dispatch according to the architecture notes?",
        "context": "In the Mission Avionics Architecture, the TelemetryBrokerSubsystem handles hardware telemetry dispatch, routing sensor packets to ground stations.",
        "reference": "The TelemetryBrokerSubsystem handles hardware telemetry dispatch.",
        "citation": "Context-Dependent Specification, Section 4.1",
    },
    {
        "id": 23,
        "topic": "Context Extraction: Multiplicity Rule",
        "question": "What is the exact multiplicity constraint between FlightController and SensorCluster?",
        "context": "Under the safety specification, each FlightController manages exactly 3 SensorCluster units, while each SensorCluster reports to exactly 1 FlightController (multiplicity 1 to 3).",
        "reference": "Each FlightController manages exactly 3 SensorCluster units (multiplicity 1 to 3).",
        "citation": "Context-Dependent Specification, Section 7.2",
    },
    {
        "id": 24,
        "topic": "Context Extraction: State Machine Event",
        "question": "What exact event transitions the subsystem from Armed to Disengaged?",
        "context": "When in the Armed state, arrival of the manualAbortSignal immediately transitions the subsystem into Disengaged, deactivating thruster relays.",
        "reference": "The manualAbortSignal event triggers the transition from Armed to Disengaged.",
        "citation": "Context-Dependent Specification, Section 9.4",
    },
    {
        "id": 25,
        "topic": "Context Extraction: Algorithm Name",
        "question": "What algorithm does the Scheduler class use for task prioritization?",
        "context": "The RealTimeScheduler class employs the EarliestDeadlineFirst algorithm to schedule high-priority interrupt handlers with deterministic latency.",
        "reference": "The RealTimeScheduler class employs the EarliestDeadlineFirst algorithm.",
        "citation": "Context-Dependent Specification, Section 11.3",
    },
]


def load_model_and_tokenizer(ckpt_path: Path):
    tokenizer_path = BASE_DIR / "models" / "tokenizer" / "tokenizer.json"
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = BookMindTransformer(ckpt["config"])
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model.to(device)
    return model, tokenizer, device


def evaluate_model_configuration(
    model: BookMindTransformer,
    tokenizer: Tokenizer,
    device: torch.device,
    config_name: str,
    rep_penalty: float,
) -> Dict[str, Any]:
    print("\n" + "=" * 80)
    print(f" EVALUATING CONFIGURATION: {config_name} (Repetition Penalty: {rep_penalty})")
    print("=" * 80)

    results = []
    correct_count = 0
    relevant_count = 0
    citation_count = 0
    repetition_count = 0
    context_extraction_success = 0
    context_extraction_total = 0

    for item in EVAL_QUESTIONS_V2:
        prompt_text = (
            f"<|system|>\nYou are BookMind, an academic assistant for 'Object-Oriented Modeling and Design with UML'. "
            f"Answer questions using the provided context.<|context|>\n{item['context']}\n"
            f"<|user|>\n{item['question']}\n<|assistant|>\n"
        )

        enc = tokenizer.encode(prompt_text)
        input_ids = torch.tensor([enc.ids], dtype=torch.long, device=device)

        with torch.no_grad():
            out = model.generate(
                input_ids,
                max_new_tokens=42,
                temperature=0.3,
                top_k=20,
                repetition_penalty=rep_penalty,
            )

        gen_tokens = out[0, len(enc.ids):].tolist()
        gen_text = tokenizer.decode(gen_tokens).strip()

        # Stop at eos if present
        if "<|eos|>" in gen_text:
            gen_text = gen_text.split("<|eos|>")[0].strip()

        # Metric 1: Citation Structure Present
        has_citation = "Sources:" in gen_text or "Chapter" in gen_text

        # Metric 2: Repetition / Looping Check
        words = gen_text.split()
        n_words = len(words)
        has_repetition = False
        if n_words >= 6:
            # Check for adjacent 2-word loop or low lexical diversity
            adjacent_duplicate = any(words[i] == words[i + 1] for i in range(n_words - 1))
            diversity = len(set(words)) / n_words
            has_repetition = adjacent_duplicate or (diversity < 0.6)

        # Metric 3: Topic Relevance
        topic_words = [w.lower() for w in item["topic"].split() if len(w) > 3] + [
            w.lower() for w in item["question"].split() if len(w) > 4
        ]
        is_relevant = any(tw in gen_text.lower() for tw in topic_words)

        # Metric 4: Factual Alignment
        ref_words = set(w.lower() for w in item["reference"].split() if len(w) > 3)
        gen_words = set(w.lower() for w in gen_text.split() if len(w) > 3)
        overlap = len(ref_words.intersection(gen_words))
        is_factually_aligned = (overlap >= 2 and is_relevant) or (overlap >= 3)

        # Metric 5: Context-Dependent Extraction
        is_extraction_question = item["id"] >= 22
        extraction_passed = False
        if is_extraction_question:
            context_extraction_total += 1
            # Check key extracted entities
            key_entities = {
                22: ["telemetrybrokersubsystem", "telemetry"],
                23: ["3", "sensorcluster", "flightcontroller"],
                24: ["manualabortsignal", "abort"],
                25: ["earliestdeadlinefirst", "deadline"],
            }
            entities = key_entities.get(item["id"], [])
            extraction_passed = any(ent in gen_text.lower() for ent in entities)
            if extraction_passed:
                context_extraction_success += 1

        if is_relevant:
            relevant_count += 1
        if is_factually_aligned:
            correct_count += 1
        if has_citation:
            citation_count += 1
        if has_repetition:
            repetition_count += 1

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
            "extraction_passed": extraction_passed if is_extraction_question else None,
        }
        results.append(record)

    total = len(EVAL_QUESTIONS_V2)
    summary = {
        "config_name": config_name,
        "repetition_penalty": rep_penalty,
        "total_questions": total,
        "topic_relevance": f"{relevant_count}/{total} ({relevant_count/total*100:.1f}%)",
        "factual_alignment": f"{correct_count}/{total} ({correct_count/total*100:.1f}%)",
        "citation_structure": f"{citation_count}/{total} ({citation_count/total*100:.1f}%)",
        "repetition_rate": f"{repetition_count}/{total} ({repetition_count/total*100:.1f}%)",
        "context_extraction": f"{context_extraction_success}/{context_extraction_total} ({context_extraction_success/context_extraction_total*100:.1f}%)",
        "raw_counts": {
            "relevant": relevant_count,
            "factual": correct_count,
            "citation": citation_count,
            "repetition": repetition_count,
            "extraction": context_extraction_success,
        },
        "results": results,
    }

    print(f"Config: {config_name} (penalty={rep_penalty})")
    print(f"  Topic Relevance   : {summary['topic_relevance']}")
    print(f"  Factual Alignment : {summary['factual_alignment']}")
    print(f"  Citation Format   : {summary['citation_structure']}")
    print(f"  Repetition Rate   : {summary['repetition_rate']}")
    print(f"  Context Extraction: {summary['context_extraction']}")

    return summary


def main():
    v1_ckpt = BASE_DIR / "models" / "checkpoints" / "bookmind_sft_best.pt"
    v2_ckpt = BASE_DIR / "models" / "checkpoints" / "bookmind_sft_v2_best.pt"

    assert v1_ckpt.exists(), f"Missing v1 checkpoint: {v1_ckpt}"
    assert v2_ckpt.exists(), f"Missing v2 checkpoint: {v2_ckpt}"

    print("======================================================================")
    print(" BookMind Phase 5.1 Comparative Quality Evaluation (25 Questions)")
    print("======================================================================")

    # 1. Evaluate v1 Baseline (penalty=1.0)
    print("\n--- Loading Model 1: v1 Baseline (bookmind_sft_best.pt) ---")
    m1, tok, dev = load_model_and_tokenizer(v1_ckpt)
    res_v1 = evaluate_model_configuration(m1, tok, dev, "v1 Baseline (bookmind_sft_best.pt)", rep_penalty=1.0)
    del m1

    # 2. Evaluate v2 with penalty=1.0
    print("\n--- Loading Model 2: v2 Re-Fine-Tuned without Penalty (rep_penalty=1.0) ---")
    m2, tok, dev = load_model_and_tokenizer(v2_ckpt)
    res_v2_raw = evaluate_model_configuration(m2, tok, dev, "v2 Re-Trained (rep_penalty=1.0)", rep_penalty=1.0)

    # 3. Evaluate v2 with penalty=1.2
    print("\n--- Loading Model 3: v2 Re-Fine-Tuned with Repetition Penalty (rep_penalty=1.2) ---")
    res_v2_penalized = evaluate_model_configuration(m2, tok, dev, "v2 Re-Trained + Repetition Penalty 1.2", rep_penalty=1.2)
    del m2

    combined_eval = {
        "evaluation_scope": "25 Diverse OOAD Unseen Questions",
        "v1_baseline": res_v1,
        "v2_unpenalized": res_v2_raw,
        "v2_penalized_1_2": res_v2_penalized,
    }

    out_file = BASE_DIR / "models" / "checkpoints" / "sft_v2_evaluation_results.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(combined_eval, f, indent=2)

    print("\n" + "=" * 80)
    print(f" Comparative evaluation saved to: {out_file}")
    print("=" * 80)


if __name__ == "__main__":
    main()
