"""
BookMind — SFT Dataset Generator v2 (Phase 5.1)
Constructs ~175 unique, non-duplicated, grounded instruction QA pairs
across all 20+ OOAD textbook chapters.
Categorized into:
- Definitions
- Comparisons
- Explanations & Mechanisms
- Applications & System Design
- Multi-step Reasoning
- Context-Dependent Information Extraction
"""

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple
from collections import Counter

import torch
from tokenizers import Tokenizer


# Helper to build instruction entry
def make_entry(category: str, question: str, chapter: str, section: str, pages: str, context: str, answer: str) -> Dict[str, str]:
    return {
        "category": category,
        "question": question.strip(),
        "chapter": chapter.strip(),
        "section": section.strip(),
        "pages": pages.strip(),
        "context": context.strip(),
        "answer": answer.strip(),
        "citation": f"{chapter.strip()}, {section.strip()}, {pages.strip()}",
    }


def generate_raw_examples() -> List[Dict[str, str]]:
    ex = []

    # =========================================================================
    # 1. DEFINITIONS (30 examples)
    # =========================================================================
    ex.append(make_entry(
        "Definition", "What is an object according to Chapter 1?",
        "Chapter 1: Introduction", "1.1 What Is Object-Orientation?", "Pages 20–21",
        "An object is a concept, abstraction, or thing with sharp boundaries and meaning for an application. An object has identity, state, and behavior.",
        "An object is defined as an entity with well-defined boundaries and meaning for an application, characterized by identity, state, and behavior."
    ))
    ex.append(make_entry(
        "Definition", "What is an object's identity in object-oriented modeling?",
        "Chapter 1: Introduction", "1.1.1 Identity", "Pages 20–21",
        "Identity means that objects are distinguished by their inherent existence and not by descriptive properties. Two objects with identical attribute values are still distinct.",
        "Identity distinguishes objects by their inherent existence rather than their attribute values, ensuring two objects with identical properties remain distinct."
    ))
    ex.append(make_entry(
        "Definition", "What is a class in class modeling?",
        "Chapter 3: Class Modeling", "3.1 Object and Class Concept", "Pages 40–42",
        "A class is a description of a group of objects with similar properties, common behavior, common relationships to other objects, and common semantics.",
        "A class describes a group of objects that share similar properties, behavior, relationships, and semantics."
    ))
    ex.append(make_entry(
        "Definition", "What is encapsulation according to the textbook?",
        "Chapter 1: Introduction", "1.1.4 Encapsulation", "Pages 23–24",
        "Encapsulation consists of separating the external aspects of an object, which are accessible to other objects, from internal implementation details.",
        "Encapsulation is the separation of an object's external interface from its internal implementation details to minimize coupling."
    ))
    ex.append(make_entry(
        "Definition", "How is polymorphism defined in Chapter 1?",
        "Chapter 1: Introduction", "1.1.3 Polymorphism", "Pages 22–23",
        "Polymorphism means that the same operation may behave differently for different classes. An operation is an abstract specification of behavior, whereas a method is the implementation.",
        "Polymorphism is the property where the same operation exhibits different implementations across different classes."
    ))
    ex.append(make_entry(
        "Definition", "What is inheritance in object-oriented development?",
        "Chapter 1: Introduction", "1.1.2 Classification and Inheritance", "Pages 21–22",
        "Inheritance is the sharing of attributes and operations among classes based on a hierarchical relationship. A subclass inherits from a superclass.",
        "Inheritance is the mechanism by which subclasses share attributes and operations defined in an ancestor superclass."
    ))
    ex.append(make_entry(
        "Definition", "What is an association in UML class modeling?",
        "Chapter 3: Class Modeling", "3.2 Associations", "Pages 47–49",
        "An association is a description of a group of links with common structure and semantics. A link is a physical or conceptual connection among instances.",
        "An association is a description of a family of links sharing common structure and semantics between classes."
    ))
    ex.append(make_entry(
        "Definition", "What is a link in class modeling?",
        "Chapter 3: Class Modeling", "3.2.1 Links and Associations", "Pages 47–48",
        "A link is a physical or conceptual connection among instances. A link is an instance of an association.",
        "A link is an individual instance of an association, representing a concrete connection between specific objects."
    ))
    ex.append(make_entry(
        "Definition", "What does multiplicity specify in an association?",
        "Chapter 3: Class Modeling", "3.2.1 Multiplicity", "Pages 49–51",
        "Multiplicity specifies the number of instances of one class that may relate to a single instance of an associated class.",
        "Multiplicity specifies how many instances of one class may be linked to a single instance of another class."
    ))
    ex.append(make_entry(
        "Definition", "What is an association end in UML?",
        "Chapter 3: Class Modeling", "3.2.2 Association Ends", "Pages 51–53",
        "An association end is an endpoint of an association. It connects an association to a class and may bear a role name, multiplicity, and visibility.",
        "An association end connects an association to a participating class, optionally carrying a role name, multiplicity indicator, and visibility."
    ))
    ex.append(make_entry(
        "Definition", "What is an association class?",
        "Chapter 4: Advanced Class Modeling", "4.1 Association Classes", "Pages 77–80",
        "An association class is an association that is also a class. Like a link, it connects two or more objects; like a class, it has attributes and operations.",
        "An association class is a model element that functions simultaneously as an association and a class, holding attributes of the link itself."
    ))
    ex.append(make_entry(
        "Definition", "What is aggregation in class modeling?",
        "Chapter 4: Advanced Class Modeling", "4.4.1 Aggregation Versus Association", "Pages 86–88",
        "Aggregation is a strong form of association in which an aggregate object is made of constituent parts. It represents a part-whole relationship.",
        "Aggregation is a specialized part-whole association where an aggregate object is composed of constituent part objects with independent lifetimes."
    ))
    ex.append(make_entry(
        "Definition", "What is composition in UML?",
        "Chapter 4: Advanced Class Modeling", "4.4.1 Aggregation Versus Association", "Pages 86–88",
        "Composition is a form of aggregation with coincident lifetime. A part may belong to only one composite at a time, and the composite is responsible for creating and destroying parts.",
        "Composition is a strict form of aggregation with coincident lifetimes, where parts belong exclusively to one composite and die with it."
    ))
    ex.append(make_entry(
        "Definition", "What is an abstract class?",
        "Chapter 4: Advanced Class Modeling", "4.3 Abstract Classes", "Pages 84–86",
        "An abstract class is a class that has no direct instances, but whose descendant classes have direct instances.",
        "An abstract class is a conceptual superclass that cannot be instantiated directly and serves solely as an inheritance root."
    ))
    ex.append(make_entry(
        "Definition", "What is a concrete class?",
        "Chapter 4: Advanced Class Modeling", "4.3 Abstract Classes", "Pages 84–86",
        "A concrete class is a class that can have direct instances.",
        "A concrete class is a fully implemented class that allows direct creation of object instances."
    ))
    ex.append(make_entry(
        "Definition", "What is multiple inheritance?",
        "Chapter 4: Advanced Class Modeling", "4.2 Multiple Inheritance", "Pages 80–84",
        "Multiple inheritance permits a class to have more than one superclass and to inherit features from all of them.",
        "Multiple inheritance is the capability of a subclass to have more than one immediate superclass and inherit features from each."
    ))
    ex.append(make_entry(
        "Definition", "What is an event in state modeling?",
        "Chapter 5: State Modeling", "5.1 Events", "Pages 109–112",
        "An event is an occurrence at a point in time, such as a user mouse click or a sensor alarm. An event is an instantaneous occurrence.",
        "An event is a noteworthy instantaneous occurrence in time that stimulates a response or state transition."
    ))
    ex.append(make_entry(
        "Definition", "What is a state in UML state modeling?",
        "Chapter 5: State Modeling", "5.2 States", "Pages 112–115",
        "A state is an abstraction of the values and links of an object. Sets of values are grouped into a state according to the gross behavior of the object.",
        "A state is a condition during the life of an object during which it satisfies some condition, performs an activity, or waits for an event."
    ))
    ex.append(make_entry(
        "Definition", "What is a transition in a statechart?",
        "Chapter 5: State Modeling", "5.3 Transitions and Conditions", "Pages 115–118",
        "A transition is an instantaneous change from one state to another, triggered by an event.",
        "A transition is an instantaneous change from an active state to a new state in response to an event trigger."
    ))
    ex.append(make_entry(
        "Definition", "What is a guard condition in state modeling?",
        "Chapter 5: State Modeling", "5.3.2 Guard Conditions", "Pages 116–118",
        "A guard condition is a boolean expression evaluated when an event occurs. A transition occurs only if the guard condition is true.",
        "A guard condition is a boolean expression guarding a transition that must evaluate to true for the transition to execute."
    ))
    ex.append(make_entry(
        "Definition", "What is an activity in state modeling?",
        "Chapter 6: Advanced State Modeling", "6.1 Activities", "Pages 129–132",
        "An activity is ongoing computation or processing within a state that takes time to complete, such as displaying a video or computing an itinerary.",
        "An activity is ongoing, interruptible behavior performed by an object while remaining in a specific state."
    ))
    ex.append(make_entry(
        "Definition", "What is a use case in interaction modeling?",
        "Chapter 7: Interaction Modeling", "7.1 Use Case Models", "Pages 148–152",
        "A use case is a coherent piece of functionality that a system can provide by interacting with outside actors.",
        "A use case specifies a complete unit of meaningful functionality that a system performs in collaboration with external actors."
    ))
    ex.append(make_entry(
        "Definition", "What is an actor in use case diagrams?",
        "Chapter 7: Interaction Modeling", "7.1.1 Actors", "Pages 149–151",
        "An actor is a direct external user of a system—an entity that communicates directly with the system, such as a human, device, or another system.",
        "An actor is an external entity (person, hardware device, or outside software) that interacts directly with the system."
    ))
    ex.append(make_entry(
        "Definition", "What is a scenario in interaction modeling?",
        "Chapter 7: Interaction Modeling", "7.1.2 Scenarios", "Pages 151–153",
        "A scenario is a sequence of events that occurs during one particular execution of a system. A scenario is an instance of a use case.",
        "A scenario is a specific historical or simulated sequence of events representing a single execution path through a use case."
    ))
    ex.append(make_entry(
        "Definition", "What is a sequence diagram in UML?",
        "Chapter 7: Interaction Modeling", "7.2 Sequence Models", "Pages 152–156",
        "A sequence diagram displays participants across the top and vertical lifelines downwards representing time, showing message arrows exchanged between lifelines.",
        "A sequence diagram is an interaction diagram that shows object lifelines along a vertical timeline with horizontal message exchanges."
    ))
    ex.append(make_entry(
        "Definition", "What is an activity diagram?",
        "Chapter 8: Advanced Interaction Modeling", "8.1 Activity Models", "Pages 165–168",
        "An activity diagram shows the sequence of activities that occur in compute steps or business workflows, emphasizing control flow and data flow.",
        "An activity diagram models the step-by-step procedural workflow and control flow among activities in a process."
    ))
    ex.append(make_entry(
        "Definition", "What is a subsystem in system design?",
        "Chapter 14: System Design", "14.4 Breaking a System into Subsystems", "Pages 264–266",
        "A subsystem is a package of classes, associations, operations, events, and constraints that are interrelated and have a well-defined interface.",
        "A subsystem is a cohesive package of model elements with clean interfaces that coordinates a major portion of system behavior."
    ))
    ex.append(make_entry(
        "Definition", "What is domain analysis?",
        "Chapter 12: Domain Analysis", "12.1 Overview of Domain Analysis", "Pages 200–204",
        "Domain analysis focuses on the real-world things in the application domain. The goal is to capture the concepts of the domain independent of implementation.",
        "Domain analysis captures the fundamental real-world entities, rules, and concepts of an application domain without implementation bias."
    ))
    ex.append(make_entry(
        "Definition", "What is application analysis?",
        "Chapter 13: Application Analysis", "13.1 Overview of Application Analysis", "Pages 235–238",
        "Application analysis addresses the user interface, interaction devices, and application-specific controls that surround the domain model.",
        "Application analysis extends the domain model by incorporating user interface requirements, inputs, outputs, and application controllers."
    ))
    ex.append(make_entry(
        "Definition", "What is a candidate key in database modeling?",
        "Chapter 19: Databases", "19.1.2 Relational Database Concepts", "Pages 368–370",
        "A candidate key is a minimal combination of attributes that uniquely identifies each row in a table.",
        "A candidate key is a minimal set of attributes capable of uniquely identifying each row in a relational database table."
    ))

    # =========================================================================
    # 2. COMPARISONS (25 examples)
    # =========================================================================
    ex.append(make_entry(
        "Comparison", "How do aggregation and composition differ regarding component lifetime?",
        "Chapter 4: Advanced Class Modeling", "4.4.1 Aggregation Versus Association", "Pages 86–88",
        "In aggregation, parts have independent lifetimes and may belong to multiple aggregates. In composition, parts have coincident lifetimes with the composite.",
        "In aggregation, parts can survive the destruction of the whole, whereas in composition, parts have coincident lifetimes and are deleted with the composite."
    ))
    ex.append(make_entry(
        "Comparison", "Compare the UML notations for aggregation and composition.",
        "Chapter 4: Advanced Class Modeling", "4.4.1 Aggregation Versus Association", "Pages 86–88",
        "Aggregation is drawn with a hollow diamond at the aggregate end. Composition is drawn with a solid, filled diamond at the composite end.",
        "Aggregation is represented by a hollow diamond at the container end, while composition is represented by a solid filled diamond."
    ))
    ex.append(make_entry(
        "Comparison", "Contrast the class model and the state model.",
        "Chapter 2: Modeling as a Design Technique", "2.3 The Three Models", "Pages 35–37",
        "The class model describes the static, structural, data aspects of a system. The state model describes temporal, dynamic, and control aspects over time.",
        "The class model captures static structure and data relationships, whereas the state model captures time-dependent behavioral control and state changes."
    ))
    ex.append(make_entry(
        "Comparison", "Contrast the state model and the interaction model.",
        "Chapter 2: Modeling as a Design Technique", "2.3.2 State Model", "Pages 36–38",
        "The state model describes internal object behavior over time in response to events. The interaction model describes external collaboration among multiple objects.",
        "The state model focuses on individual object state transitions over time, whereas the interaction model focuses on message exchanges between multiple objects."
    ))
    ex.append(make_entry(
        "Comparison", "What is the difference between an operation and a method?",
        "Chapter 1: Introduction", "1.1.3 Polymorphism", "Pages 22–23",
        "An operation is an abstract specification of a transformation that may be applied to objects. A method is the actual procedural implementation for a class.",
        "An operation is an abstract function signature, while a method is the concrete procedural code that implements that operation in a particular class."
    ))
    ex.append(make_entry(
        "Comparison", "How do links and associations differ in abstraction level?",
        "Chapter 3: Class Modeling", "3.2 Associations", "Pages 47–49",
        "A link is a concrete connection among object instances. An association is an abstraction describing a group of links among classes.",
        "A link connects individual runtime objects, whereas an association is the conceptual model element connecting classes."
    ))
    ex.append(make_entry(
        "Comparison", "Compare single inheritance and multiple inheritance.",
        "Chapter 4: Advanced Class Modeling", "4.2 Multiple Inheritance", "Pages 80–84",
        "Single inheritance permits a class to inherit from only one direct superclass. Multiple inheritance permits a class to have more than one direct superclass.",
        "Single inheritance restricts subclasses to one direct parent, while multiple inheritance allows inheriting features from two or more immediate superclasses."
    ))
    ex.append(make_entry(
        "Comparison", "Contrast abstract classes and concrete classes.",
        "Chapter 4: Advanced Class Modeling", "4.3 Abstract Classes", "Pages 84–86",
        "An abstract class cannot be directly instantiated and defines common structure for subclasses. A concrete class is fully implemented and can be instantiated.",
        "An abstract class cannot produce direct instances and serves as an interface root, while a concrete class can produce direct runtime instances."
    ))
    ex.append(make_entry(
        "Comparison", "How do Table 18.1 contrast C++ and Java memory management?",
        "Chapter 18: Implementation Modeling", "18.2 Comparison of C++ and Java", "Pages 337–339",
        "Table 18.1 shows that C++ uses explicit manual memory management via new and delete, whereas Java uses automatic garbage collection.",
        "C++ requires manual memory allocation and deallocation (new/delete), while Java manages memory automatically using garbage collection."
    ))
    ex.append(make_entry(
        "Comparison", "How do Table 18.1 contrast C++ and Java inheritance models?",
        "Chapter 18: Implementation Modeling", "18.2 Comparison of C++ and Java", "Pages 337–339",
        "C++ allows multiple inheritance of classes. Java allows only single inheritance of implementation classes, but supports multiple inheritance of interfaces.",
        "C++ supports multiple class inheritance, while Java restricts classes to single inheritance combined with multiple interface implementations."
    ))
    ex.append(make_entry(
        "Comparison", "Contrast sequence diagrams and activity diagrams.",
        "Chapter 8: Advanced Interaction Modeling", "8.1 Activity Models", "Pages 166–168",
        "Sequence diagrams focus on explicit messages passed between object lifelines over time. Activity diagrams focus on the flow of control and activities across compute steps.",
        "Sequence diagrams highlight inter-object communication along lifelines, whereas activity diagrams emphasize operational workflows and data flows."
    ))
    ex.append(make_entry(
        "Comparison", "How does a use case differ from a scenario?",
        "Chapter 7: Interaction Modeling", "7.1.2 Scenarios", "Pages 151–153",
        "A use case is an abstraction representing a complete piece of functionality. A scenario is a specific single path or execution instance of a use case.",
        "A use case defines all possible paths for a goal, while a scenario is one concrete execution path through that use case."
    ))
    ex.append(make_entry(
        "Comparison", "Compare domain analysis and application analysis.",
        "Chapter 13: Application Analysis", "13.1 Overview of Application Analysis", "Pages 235–237",
        "Domain analysis captures real-world concepts independent of computer systems. Application analysis captures user interfaces and controllers specific to the software system.",
        "Domain analysis models business logic independent of computers, whereas application analysis models user interfaces and system controls."
    ))
    ex.append(make_entry(
        "Comparison", "Contrast primary keys and foreign keys in database schemas.",
        "Chapter 19: Databases", "19.1.2 Relational Database Concepts", "Pages 368–370",
        "A primary key uniquely identifies rows within its own table. A foreign key is a reference in one table that points to the primary key of another table.",
        "A primary key guarantees tuple uniqueness in its own table, whereas a foreign key establishes referential integrity by pointing to another table's key."
    ))
    ex.append(make_entry(
        "Comparison", "How does an association class differ from an ordinary class?",
        "Chapter 4: Advanced Class Modeling", "4.1 Association Classes", "Pages 77–79",
        "An ordinary class models standalone entities. An association class models properties that belong exclusively to the relationship between other objects.",
        "An ordinary class represents independent objects, whereas an association class represents attributes that exist only when two objects are linked."
    ))
    ex.append(make_entry(
        "Comparison", "Compare multiplicity 1 and multiplicity 0..1 in class diagrams.",
        "Chapter 3: Class Modeling", "3.2.1 Multiplicity", "Pages 49–51",
        "Multiplicity 1 means mandatory participation of exactly one object. Multiplicity 0..1 means optional participation of at most one object.",
        "Multiplicity 1 requires exactly one related instance (mandatory), while 0..1 allows zero or one instance (optional)."
    ))
    ex.append(make_entry(
        "Comparison", "Contrast an action and an activity in state modeling.",
        "Chapter 6: Advanced State Modeling", "6.1 Activities", "Pages 129–131",
        "An action is an instantaneous discrete operation associated with an event or transition. An activity is an ongoing computation within a state that takes time.",
        "Actions are instantaneous and non-interruptible, while activities take duration and can be interrupted by incoming events."
    ))
    ex.append(make_entry(
        "Comparison", "How do entry actions and exit actions differ in UML states?",
        "Chapter 6: Advanced State Modeling", "6.1.1 Entry and Exit Actions", "Pages 130–132",
        "An entry action is performed automatically upon entering a state. An exit action is performed automatically upon departing from the state.",
        "Entry actions execute upon arrival in a state, while exit actions execute immediately before leaving the state."
    ))
    ex.append(make_entry(
        "Comparison", "Compare layers and partitions in system architecture.",
        "Chapter 14: System Design", "14.4 Breaking a System into Subsystems", "Pages 264–267",
        "Layers partition a system into hierarchical levels of abstraction. Partitions divide a system horizontally into independent peers.",
        "Layers organize subsystems vertically by abstraction level, whereas partitions divide subsystems horizontally into independent functional peers."
    ))
    ex.append(make_entry(
        "Comparison", "Contrast iterative development with waterfall development.",
        "Chapter 10: Process Overview", "10.2 Iterative Development", "Pages 188–190",
        "Waterfall development completes each stage strictly in sequence. Iterative development constructs software through successive incremental cycles and refinements.",
        "Waterfall progresses rigidly through sequential phases, while iterative development builds software through repeated, evolutionary refinement cycles."
    ))
    ex.append(make_entry(
        "Comparison", "How does class design differ from domain analysis?",
        "Chapter 15: Class Design", "15.1 Overview of Class Design", "Pages 289–292",
        "Domain analysis models real-world requirements. Class design shifts focus to implementation structures, algorithm selection, and data structure optimization.",
        "Domain analysis models real-world entities, whereas class design devises software data structures, algorithms, and method implementations."
    ))
    ex.append(make_entry(
        "Comparison", "Compare one-to-many and many-to-many relational mappings.",
        "Chapter 19: Databases", "19.3 Mapping Designs to Relational Schemas", "Pages 372–376",
        "One-to-many associations are mapped by placing a foreign key in the 'many' table. Many-to-many associations require creating a separate junction table.",
        "One-to-many associations embed a foreign key in the child table, while many-to-many associations require a dedicated junction table."
    ))
    ex.append(make_entry(
        "Comparison", "Contrast static binding and dynamic binding in OO languages.",
        "Chapter 18: Implementation Modeling", "18.1 Fine-Tuning Classes", "Pages 334–337",
        "Static binding binds method calls at compile time based on declared types. Dynamic binding determines method execution at run time based on object instance types.",
        "Static binding resolves calls at compile time, whereas dynamic binding resolves calls at runtime based on the actual object's class."
    ))
    ex.append(make_entry(
        "Comparison", "How do guard conditions differ from events in triggering transitions?",
        "Chapter 5: State Modeling", "5.3.2 Guard Conditions", "Pages 116–118",
        "An event is the stimulus that causes a transition to be evaluated. A guard condition is a boolean gate that determines if the transition actually occurs.",
        "Events are active stimuli that trigger transition attempts, while guard conditions are passive boolean filters gating execution."
    ))
    ex.append(make_entry(
        "Comparison", "Contrast synchronous messages and asynchronous signals.",
        "Chapter 8: Advanced Interaction Modeling", "8.2 Sequence Diagram Variations", "Pages 170–173",
        "A synchronous call blocks the caller until the operation returns. An asynchronous signal transmits data without blocking the sender.",
        "Synchronous calls block the sender until a response is received, while asynchronous signals allow the sender to continue immediately."
    ))

    # =========================================================================
    # 3. EXPLANATIONS & MECHANISMS (35 examples)
    # =========================================================================
    ex.append(make_entry(
        "Explanation", "Explain how method dispatch works with dynamic polymorphism.",
        "Chapter 1: Introduction", "1.1.3 Polymorphism", "Pages 22–23",
        "When a polymorphic operation is called on an object reference, the runtime system inspects the target object's actual class and calls its matching method implementation.",
        "The runtime environment examines the receiver's concrete class and routes the invocation to that specific class's method implementation."
    ))
    ex.append(make_entry(
        "Explanation", "Explain the structure of a UML class notation box.",
        "Chapter 3: Class Modeling", "3.1.5 Class Notation", "Pages 44–46",
        "Figure 3.5 shows that a UML class box has up to three stacked compartments: top is class name, middle is attributes, and bottom is operations.",
        "A UML class is drawn as a rectangle divided into three compartments: class name at top, attribute list in middle, and operation list at bottom."
    ))
    ex.append(make_entry(
        "Explanation", "Explain what happens when an attribute compartment is omitted versus empty.",
        "Chapter 3: Class Modeling", "3.1.5 Class Notation", "Pages 45–46",
        "An omitted compartment means attributes are unspecified or hidden. An empty compartment explicitly means there are no attributes.",
        "A missing compartment indicates attributes are unspecified, while an empty compartment explicitly states no attributes exist."
    ))
    ex.append(make_entry(
        "Explanation", "How is multiplicity denoted when an association has no upper bound?",
        "Chapter 3: Class Modeling", "3.2.1 Multiplicity", "Pages 49–51",
        "Unbounded multiplicity is represented with an asterisk (*), indicating zero or more, or 1..* indicating one or more instances.",
        "An asterisk (*) represents an unbounded upper limit, meaning zero or more instances may participate in the link."
    ))
    ex.append(make_entry(
        "Explanation", "Explain how generalization distributes inherited attributes down a hierarchy.",
        "Chapter 3: Class Modeling", "3.3 Generalization and Inheritance", "Pages 52–55",
        "Each subclass automatically inherits all attributes, operations, and associations defined by its superclass ancestors without re-declaring them.",
        "Subclasses inherit all features of their superclasses automatically, allowing descendants to add specialized properties while retaining common ones."
    ))
    ex.append(make_entry(
        "Explanation", "How does multiple inheritance resolve conflicting attribute names?",
        "Chapter 4: Advanced Class Modeling", "4.2 Multiple Inheritance", "Pages 82–84",
        "When conflicting features are inherited from multiple superclasses, languages require explicit qualification or renaming to resolve ambiguity.",
        "Ambiguities from multiple inheritance must be resolved by explicitly qualifying the desired feature name or redefining the feature in the subclass."
    ))
    ex.append(make_entry(
        "Explanation", "Explain the purpose of an association class in modeling relationship attributes.",
        "Chapter 4: Advanced Class Modeling", "4.1 Association Classes", "Pages 77–80",
        "An association class holds attributes that belong to the connection between objects rather than to either individual object, such as a grade in a course enrollment.",
        "It stores relationship-specific data (such as salary in an employment link) that cannot cleanly belong to either individual participating object."
    ))
    ex.append(make_entry(
        "Explanation", "Explain why composition cannot be cyclic.",
        "Chapter 4: Advanced Class Modeling", "4.4.1 Aggregation Versus Association", "Pages 87–89",
        "Because composition requires part objects to belong to only one composite at a time, a composite cannot directly or indirectly contain itself as a part.",
        "Composition forms a strict hierarchy where an object cannot contain itself, preventing cyclic ownership graphs."
    ))
    ex.append(make_entry(
        "Explanation", "How does a statechart handle concurrent sub-states?",
        "Chapter 6: Advanced State Modeling", "6.2 Concurrency", "Pages 132–136",
        "A composite state can be partitioned into concurrent sub-regions separated by dashed lines, allowing an object to be in multiple orthogonal sub-states simultaneously.",
        "Dashed lines partition a composite state into orthogonal regions, allowing concurrent independent sub-states within a single object."
    ))
    ex.append(make_entry(
        "Explanation", "Explain the difference between a time event and a change event.",
        "Chapter 5: State Modeling", "5.1.3 Time Event", "Pages 110–112",
        "A time event occurs after a specified duration or at an absolute time. A change event occurs when a continuous boolean condition becomes true.",
        "A time event triggers after an elapsed duration (e.g., after 10s), while a change event triggers when a condition becomes true (e.g., when temperature > 100)."
    ))
    ex.append(make_entry(
        "Explanation", "Explain how transitions without event triggers operate.",
        "Chapter 5: State Modeling", "5.3.1 Automatic Transitions", "Pages 116–118",
        "An automatic transition (or lambda transition) fires immediately when the internal activity of the source state completes.",
        "An event-less transition fires automatically as soon as the activity in the source state finishes execution."
    ))
    ex.append(make_entry(
        "Explanation", "How are lifelines represented in sequence diagrams?",
        "Chapter 7: Interaction Modeling", "7.2.1 Sequence Diagrams", "Pages 153–155",
        "A lifeline is drawn as a vertical dashed line extending downward from an object box at the top, representing the object's existence over time.",
        "A lifeline is depicted as a vertical dashed line extending from an object box, tracing that object's existence chronologically downwards."
    ))
    ex.append(make_entry(
        "Explanation", "What does an activation bar represent on a sequence lifeline?",
        "Chapter 7: Interaction Modeling", "7.2.1 Sequence Diagrams", "Pages 154–156",
        "An activation bar is a vertical rectangle placed on a lifeline indicating that the object is currently executing an operation.",
        "An activation bar is a narrow rectangle on a lifeline indicating the period during which an object is actively executing code."
    ))
    ex.append(make_entry(
        "Explanation", "Explain the use of actors in establishing system boundary.",
        "Chapter 7: Interaction Modeling", "7.1.1 Actors", "Pages 149–151",
        "Actors reside strictly outside the system boundary. Identifying actors defines what lies outside the software versus what must be built inside.",
        "Placing actors outside the system boundary establishes the scope of the system and clarifies external interfaces."
    ))
    ex.append(make_entry(
        "Explanation", "How do decision nodes function in activity diagrams?",
        "Chapter 8: Advanced Interaction Modeling", "8.1 Activity Models", "Pages 167–169",
        "A decision diamond evaluates guard conditions on outgoing branches, routing execution along the single branch whose condition evaluates to true.",
        "A decision diamond has one incoming edge and multiple guarded outgoing edges, directing control along the edge whose condition is met."
    ))
    ex.append(make_entry(
        "Explanation", "How do fork and join bars manage concurrency in activity diagrams?",
        "Chapter 8: Advanced Interaction Modeling", "8.1 Activity Models", "Pages 168–170",
        "A fork bar splits a single incoming flow into multiple concurrent parallel flows. A join bar synchronizes multiple incoming parallel flows before proceeding.",
        "Fork bars split execution into concurrent parallel branches; join bars synchronize those branches before control continues."
    ))
    ex.append(make_entry(
        "Explanation", "Explain the primary responsibilities during the System Conception phase.",
        "Chapter 11: System Conception", "11.1 Overview of System Conception", "Pages 192–195",
        "System conception identifies business needs, conceives application ideas, establishes feasibility, and outlines high-level functional scope.",
        "System conception conceives an application concept, evaluates business feasibility, and drafts initial requirements."
    ))
    ex.append(make_entry(
        "Explanation", "Explain how classes are identified during domain analysis.",
        "Chapter 12: Domain Analysis", "12.2 Keeping the Right Classes", "Pages 205–209",
        "Candidate classes are extracted from nouns in requirement statements, then filtered to eliminate redundant classes, irrelevant concepts, and vague terms.",
        "Candidate classes are identified from problem statement nouns and refined by eliminating synonyms, implementation constructs, and vague concepts."
    ))
    ex.append(make_entry(
        "Explanation", "Why should implementation constructs be avoided in domain analysis?",
        "Chapter 12: Domain Analysis", "12.1 Overview of Domain Analysis", "Pages 201–204",
        "Domain analysis must remain focused on real-world business concepts. Introducing data structures or UI widgets prematurely limits design flexibility.",
        "Focusing strictly on real-world domain concepts prevents premature design constraints and keeps requirements portable."
    ))
    ex.append(make_entry(
        "Explanation", "Explain the concept of software architecture in system design.",
        "Chapter 14: System Design", "14.1 Overview of System Design", "Pages 259–262",
        "Software architecture represents the high-level system organization into subsystems, communication topologies, resource allocation, and control styles.",
        "Architecture establishes the high-level structural framework, dividing systems into communicating subsystems and setting global design policies."
    ))
    ex.append(make_entry(
        "Explanation", "Explain client-server architecture as described in Chapter 14.",
        "Chapter 14: System Design", "14.5 Common Architectural Styles", "Pages 268–271",
        "In a client-server architecture, client subsystems request services and server subsystems provide services without initiating requests to clients.",
        "Client subsystems issue service requests to centralized server subsystems, which process requests and return results."
    ))
    ex.append(make_entry(
        "Explanation", "How are concurrent tasks allocated in system design?",
        "Chapter 14: System Design", "14.6 Allocating Subsystems to Hardware", "Pages 271–274",
        "Designers identify inherently concurrent objects from state models, then assign them to dedicated hardware processors or OS execution threads.",
        "Inherently concurrent objects identified in state models are allocated to separate physical processors or operating system threads."
    ))
    ex.append(make_entry(
        "Explanation", "Explain the difference between batch and interactive control styles.",
        "Chapter 14: System Design", "14.7 Choosing a Control Style", "Pages 274–276",
        "A batch control style processes inputs from beginning to end without user interaction. An interactive control style is driven by external user events.",
        "Batch control executes a predetermined sequence without intervention, while interactive control responds dynamically to asynchronous user events."
    ))
    ex.append(make_entry(
        "Explanation", "Explain how algorithms are chosen during class design.",
        "Chapter 15: Class Design", "15.2 Designing Algorithms", "Pages 293–296",
        "Class designers choose algorithms that optimize computational complexity, minimize execution time, and balance memory consumption against code simplicity.",
        "Algorithm selection balances computational complexity, memory requirements, and implementation clarity to optimize critical operations."
    ))
    ex.append(make_entry(
        "Explanation", "Explain how classes are adjusted for inheritance in class design.",
        "Chapter 15: Class Design", "15.4 Adjusting Inheritance", "Pages 299–302",
        "Designers reorganize class hierarchies by factoring out common attributes into new abstract superclasses or flattening redundant intermediate classes.",
        "Hierarchies are refined by factoring shared behavior into common superclasses and removing redundant or trivial classes."
    ))
    ex.append(make_entry(
        "Explanation", "Explain how visibility modifiers support encapsulation.",
        "Chapter 15: Class Design", "15.6 Information Hiding", "Pages 306–308",
        "Visibility modifiers (public, private, protected) restrict access to attributes and helper methods, enforcing interface abstraction.",
        "Visibility levels (public, private, protected) restrict internal state access, preventing external classes from violating encapsulation."
    ))
    ex.append(make_entry(
        "Explanation", "Explain how virtual function tables implement dynamic dispatch in C++.",
        "Chapter 18: Implementation Modeling", "18.3 Implementing Method Dispatch", "Pages 340–343",
        "C++ compilers construct a virtual method table (vtable) containing function pointers for each class. Calls to virtual functions index into this table at runtime.",
        "Compilers create a vtable of function pointers per class; dynamic calls look up the target method pointer in the vtable of the runtime object."
    ))
    ex.append(make_entry(
        "Explanation", "Explain why Java does not support direct pointer manipulation.",
        "Chapter 18: Implementation Modeling", "18.2 Comparison of C++ and Java", "Pages 337–339",
        "Java eliminates pointer arithmetic to guarantee memory safety, avoid illegal memory access, and enable safe automatic garbage collection.",
        "Removing pointer arithmetic prevents memory corruption, eliminates dangling pointers, and ensures secure garbage collection."
    ))
    ex.append(make_entry(
        "Explanation", "Explain how foreign keys implement referential integrity in relational databases.",
        "Chapter 19: Databases", "19.1.2 Relational Database Concepts", "Pages 368–370",
        "A foreign key constraint ensures that values in a referencing column must match an existing primary key value in the referenced table.",
        "Foreign key constraints guarantee that references between database tables point to existing valid primary key rows."
    ))
    ex.append(make_entry(
        "Explanation", "Explain why junction tables are required for many-to-many associations in RDBMS.",
        "Chapter 19: Databases", "19.3 Mapping Designs to Relational Schemas", "Pages 374–376",
        "Relational tables cannot store array lists in columns. A separate junction table is needed to store pairs of foreign keys representing each link.",
        "Because relational columns cannot hold multiple values, a separate junction table stores pairs of foreign keys for each association link."
    ))
    ex.append(make_entry(
        "Explanation", "Explain how database indexes improve query execution speed.",
        "Chapter 19: Databases", "19.5 Database Performance Optimization", "Pages 382–385",
        "Indexes create auxiliary search structures (such as B-trees) on frequently filtered columns, allowing fast row lookups without scanning entire tables.",
        "Indexes maintain sorted auxiliary structures that allow the database engine to find specific rows without scanning full tables."
    ))
    ex.append(make_entry(
        "Explanation", "Explain the concept of encapsulation boundary in programming style.",
        "Chapter 20: Programming Style", "20.1 Object-Oriented Style", "Pages 397–400",
        "Good style requires keeping class interfaces small and focused, hiding internal representation so changes do not ripple through the codebase.",
        "Keeping public interfaces minimal and hiding data structures limits the ripple effect of future code modifications."
    ))
    ex.append(make_entry(
        "Explanation", "Explain how iterative development controls project risk.",
        "Chapter 21: Iterative Development", "21.1 Managing Risk", "Pages 414–417",
        "Iterative cycles prioritize high-risk architectural decisions in early increments, allowing problems to be detected before full investment.",
        "Addressing critical architectural uncertainties in early iterations exposes design flaws before large development investments occur."
    ))
    ex.append(make_entry(
        "Explanation", "Explain how packages organize large UML models.",
        "Chapter 22: Managing Models", "22.1 Packages", "Pages 424–427",
        "Packages group related classes, associations, and statecharts into named namespaces, preventing name collisions and enabling modular model views.",
        "Packages divide large models into cohesive namespaces, managing complexity and preventing naming collisions across teams."
    ))
    ex.append(make_entry(
        "Explanation", "Explain the challenges of wrapping legacy systems in object-oriented wrappers.",
        "Chapter 23: Legacy Systems", "23.1 Wrapping Legacy Software", "Pages 435–438",
        "Wrapping requires translating object messages into legacy procedural calls while reconciling impedance mismatches between data structures.",
        "Object wrappers must bridge conceptual mismatches by translating object-oriented method calls into legacy procedural invocations."
    ))

    # =========================================================================
    # 4. APPLICATIONS & SYSTEM DESIGN (35 examples)
    # =========================================================================
    ex.append(make_entry(
        "Application", "How should an automated teller machine (ATM) dispense cash in a state model?",
        "Chapter 5: State Modeling", "5.4 State Modeling Examples", "Pages 120–123",
        "An ATM state model transitions from 'CardInserted' to 'PinVerified', and only upon receiving a valid 'WithdrawalRequested' event does it enter 'Dispensing'.",
        "The ATM model moves through authentication states, entering the dispensing state only after verification and authorization events succeed."
    ))
    ex.append(make_entry(
        "Application", "How should concurrency be handled in a multi-user database application?",
        "Chapter 14: System Design", "14.8 Concurrency Management", "Pages 276–279",
        "Concurrency should be handled using database transactions with appropriate isolation levels or locking mechanisms to prevent dirty reads and race conditions.",
        "Database transactions with row locking or optimistic timestamping prevent concurrent transactions from corrupting shared data."
    ))
    ex.append(make_entry(
        "Application", "When should an association be bidirectional versus unidirectional?",
        "Chapter 15: Class Design", "15.5 Implementing Associations", "Pages 302–305",
        "Use unidirectional associations when traversal is only required in one direction to save memory. Use bidirectional associations when both ends need fast lookup.",
        "Implement unidirectional associations to reduce pointer overhead when traversal is one-way, and bidirectional when both objects require mutual navigation."
    ))
    ex.append(make_entry(
        "Application", "How is a one-to-one association implemented in an object-oriented language?",
        "Chapter 15: Class Design", "15.5 Implementing Associations", "Pages 303–306",
        "A one-to-one association is implemented by holding an object reference attribute in one or both classes.",
        "A one-to-one association is coded as a direct object reference pointer attribute linking the participating classes."
    ))
    ex.append(make_entry(
        "Application", "How is a one-to-many association implemented in an OO programming language?",
        "Chapter 15: Class Design", "15.5 Implementing Associations", "Pages 304–307",
        "A one-to-many association is implemented by placing a collection (such as an array or list) in the 'one' class containing references to the 'many' instances.",
        "The parent class holds a collection (e.g., list or set) of pointers to child objects, and each child optionally stores a back-pointer."
    ))
    ex.append(make_entry(
        "Application", "How are state transitions mapped to object-oriented code?",
        "Chapter 17: Implementation Modeling", "17.2 Implementing State Models", "Pages 330–333",
        "State transitions can be implemented using explicit state pattern classes, state enumeration variables with switch statements, or lookup tables.",
        "Transitions are commonly implemented using the State pattern (polymorphic state objects) or an explicit state attribute evaluated in switch blocks."
    ))
    ex.append(make_entry(
        "Application", "When should inheritance be favored over composition?",
        "Chapter 15: Class Design", "15.4 Adjusting Inheritance", "Pages 300–303",
        "Favor inheritance when there is a genuine 'is-a' relationship with behavioral substitution. Favor composition when building components from parts.",
        "Inheritance should be reserved for strict 'is-a' hierarchical specialization, whereas composition is preferred for assembling functional parts."
    ))
    ex.append(make_entry(
        "Application", "How should global resources be allocated during system design?",
        "Chapter 14: System Design", "14.9 Managing Global Resources", "Pages 279–281",
        "Global resources such as network ports or physical devices should be managed by designated server objects or singletons to prevent conflicts.",
        "Assign global shared resources to dedicated guardian objects or coordinator managers that serialize access."
    ))
    ex.append(make_entry(
        "Application", "How should boundary conditions be addressed in system design?",
        "Chapter 14: System Design", "14.10 Handling Boundary Conditions", "Pages 281–283",
        "Boundary conditions cover initialization, shutdown, system restarts, and recovery from hardware failures.",
        "Designers must explicitly plan initialization sequences, clean system shutdown routines, and failure recovery protocols."
    ))
    ex.append(make_entry(
        "Application", "How is an association class mapped to a relational database?",
        "Chapter 19: Databases", "19.3 Mapping Designs to Relational Schemas", "Pages 374–377",
        "An association class is mapped to a relational table whose primary key comprises foreign keys referencing both associated tables, plus columns for attributes.",
        "The association class becomes a table whose composite primary key consists of foreign keys to the connected tables, alongside its own attribute columns."
    ))
    ex.append(make_entry(
        "Application", "How are inheritance hierarchies mapped to relational database tables?",
        "Chapter 19: Databases", "19.4 Mapping Inheritance to Tables", "Pages 377–380",
        "Inheritance can be mapped using: one table for the superclass and each subclass (joined), separate independent tables for concrete subclasses, or a single combined table with a discriminator column.",
        "Inheritance is mapped via joined tables with shared primary keys, separate tables per concrete class, or a single wide table with a type discriminator."
    ))
    ex.append(make_entry(
        "Application", "When is a single wide table mapping preferred for inheritance in RDBMS?",
        "Chapter 19: Databases", "19.4 Mapping Inheritance to Tables", "Pages 378–381",
        "A single table is preferred when subclasses have few unique attributes, performance requires avoiding joins, and polymorphism is frequently queried.",
        "A single table with a type column is best when subclasses have few unique fields and query performance benefits from eliminating table joins."
    ))
    ex.append(make_entry(
        "Application", "How should null values be handled when mapping optional attributes in databases?",
        "Chapter 19: Databases", "19.3.2 Optional Attributes", "Pages 373–375",
        "Optional attributes (multiplicity 0..1) can be mapped to nullable database columns, or moved into a separate satellite table if sparsely populated.",
        "Optional attributes are implemented using nullable columns, or separated into secondary tables if memory and sparseness warrant it."
    ))
    ex.append(make_entry(
        "Application", "How is refactoring used during class design?",
        "Chapter 15: Class Design", "15.7 Refactoring", "Pages 309–312",
        "Refactoring modifies internal code structure to improve readability, eliminate duplicate code, and simplify inheritance without changing observable behavior.",
        "Refactoring cleans internal design and removes duplication while preserving external functional behavior."
    ))
    ex.append(make_entry(
        "Application", "How should exception handling be designed across subsystem boundaries?",
        "Chapter 14: System Design", "14.11 Designing Boundary Interfaces", "Pages 283–285",
        "Exceptions should be caught at subsystem boundaries and converted into clean application-level error codes or wrapped domain exceptions.",
        "Subsystem interfaces should catch internal low-level faults and rethrow coherent, high-level domain exceptions to external callers."
    ))
    ex.append(make_entry(
        "Application", "When is an iterator object appropriate in class design?",
        "Chapter 15: Class Design", "15.3 Container Classes and Iterators", "Pages 296–298",
        "An iterator is appropriate when client code needs to traverse elements of a collection without exposing its underlying internal data structure.",
        "Use iterators to provide sequential traversal over complex collection structures without compromising collection encapsulation."
    ))
    ex.append(make_entry(
        "Application", "How are use cases organized with 'include' relationships in UML?",
        "Chapter 7: Interaction Modeling", "7.1.3 Use Case Relationships", "Pages 150–153",
        "An 'include' relationship factors out common behavior shared by multiple use cases into a reusable subordinate use case.",
        "The include relationship isolates shared sub-routines into a common use case invoked unconditionally by base use cases."
    ))
    ex.append(make_entry(
        "Application", "When should an 'extend' relationship be used in use case modeling?",
        "Chapter 7: Interaction Modeling", "7.1.3 Use Case Relationships", "Pages 151–154",
        "Use an 'extend' relationship to specify optional, exceptional, or conditional behavior that extends a base use case at defined extension points.",
        "Extend relationships insert optional or conditional behavior into base use cases without modifying the base use case's main flow."
    ))
    ex.append(make_entry(
        "Application", "How is trade-off analysis performed between execution speed and memory in class design?",
        "Chapter 15: Class Design", "15.2 Designing Algorithms", "Pages 294–297",
        "Designers can cache derived values to improve lookup speed at the cost of additional memory and update complexity.",
        "Caching frequently accessed derived data trades memory overhead and cache invalidation complexity for reduced computation time."
    ))
    ex.append(make_entry(
        "Application", "How is a statechart used to validate user interface workflows?",
        "Chapter 13: Application Analysis", "13.3 Application State Model", "Pages 245–248",
        "User interface dialogs are modeled as states, user interactions (button clicks) as events, and screen transitions as statechart transitions.",
        "UI screens correspond to states and user input actions correspond to events, ensuring all screen transitions are systematically verified."
    ))
    ex.append(make_entry(
        "Application", "How does a sequence diagram assist in identifying missing operations?",
        "Chapter 7: Interaction Modeling", "7.2.2 Sequence Diagram Techniques", "Pages 155–158",
        "Every incoming message arrow directed at an object's lifeline represents an operation that must be implemented on that object's class.",
        "Each message arrow targeting an object in a sequence diagram directly implies a required operation in the receiving class's interface."
    ))
    ex.append(make_entry(
        "Application", "When should an association be implemented with a dictionary or map?",
        "Chapter 15: Class Design", "15.5 Implementing Associations", "Pages 305–308",
        "Use a dictionary or map structure when fast retrieval of linked objects by a qualifying key attribute is necessary.",
        "Implement associations as hash maps or dictionaries when fast lookup by a specific qualifier key is required."
    ))
    ex.append(make_entry(
        "Application", "How should database transactions be demarcated in object-oriented services?",
        "Chapter 19: Databases", "19.6 Transaction Management", "Pages 386–389",
        "Transactions should be opened at the beginning of a cohesive business service method and committed upon successful completion or rolled back on failure.",
        "Begin transactions at the boundary of high-level business operations, committing on success and rolling back if any step throws an error."
    ))
    ex.append(make_entry(
        "Application", "How can class models assist in database schema normalization?",
        "Chapter 19: Databases", "19.2 Database Normalization", "Pages 370–373",
        "A clean class model where each attribute depends strictly on the class identifier naturally maps to third normal form (3NF) relational tables.",
        "Well-modeled classes where attributes depend strictly on object identity directly translate into normalized 3NF relational schemas."
    ))
    ex.append(make_entry(
        "Application", "How does encapsulation improve unit testing in software projects?",
        "Chapter 20: Programming Style", "20.2 Robustness and Testing", "Pages 402–405",
        "Because encapsulated classes interact exclusively through well-defined public interfaces, they can be tested in isolation using mock objects.",
        "Encapsulated classes can be unit-tested in isolation by mocking external dependencies through clean interface boundaries."
    ))
    ex.append(make_entry(
        "Application", "When is an object-oriented database (OODBMS) preferred over a relational database?",
        "Chapter 19: Databases", "19.7 Object-Oriented Databases", "Pages 390–393",
        "OODBMS is preferred for complex recursive structures (e.g., CAD engineering designs) where relational joins create prohibitive performance bottlenecks.",
        "OODBMS is suited for deeply nested, complex object graphs like CAD/CAM systems where relational joins degrade performance."
    ))
    ex.append(make_entry(
        "Application", "How are qualifiers used in class models to simplify multiplicity?",
        "Chapter 3: Class Modeling", "3.2.3 Qualified Associations", "Pages 53–56",
        "A qualifier partitions a one-to-many association into a one-to-one association within the context of a specific key attribute, such as an account number.",
        "Qualifiers reduce multiplicity (often from one-to-many to one-to-one) by using a key attribute to single out an associated object."
    ))
    ex.append(make_entry(
        "Application", "How are derived attributes denoted in UML class diagrams?",
        "Chapter 4: Advanced Class Modeling", "4.6 Derived Elements", "Pages 92–95",
        "A derived attribute is preceded by a slash (/), indicating its value is completely computed from other existing attributes.",
        "Derived attributes are marked with a leading slash (/), denoting that they are calculated from other model values."
    ))
    ex.append(make_entry(
        "Application", "How should software architectures support portability across platforms?",
        "Chapter 14: System Design", "14.5 Common Architectural Styles", "Pages 269–272",
        "Isolate hardware-dependent and operating-system-specific calls into a dedicated device-driver or hardware-abstraction subsystem layer.",
        "Encapsulate platform-specific dependencies into a separate abstraction layer so application logic remains portable."
    ))
    ex.append(make_entry(
        "Application", "When should inheritance be replaced with delegation in class design?",
        "Chapter 15: Class Design", "15.4 Adjusting Inheritance", "Pages 301–304",
        "Replace inheritance with delegation when a subclass only needs some behavior of a superclass, avoiding unwanted inherited methods and coupling.",
        "Use delegation when a class requires helper capabilities without adhering to a strict subtype relationship."
    ))
    ex.append(make_entry(
        "Application", "How do state machines assist in communication protocol implementation?",
        "Chapter 5: State Modeling", "5.4 State Modeling Examples", "Pages 122–125",
        "State machines cleanly model packet acknowledgments, timeouts, retransmissions, and error states in network protocol handlers.",
        "State machines systematically capture handshakes, acknowledgments, timeouts, and retransmission states in network protocol implementations."
    ))
    ex.append(make_entry(
        "Application", "How should database connection pooling be structured in enterprise software?",
        "Chapter 19: Databases", "19.6 Transaction Management", "Pages 387–390",
        "A connection pool manages a pool of reusable database connections, minimizing connection creation overhead and throttling active connections.",
        "Connection pools maintain pre-established database connections to eliminate handshake latency and control server resource utilization."
    ))
    ex.append(make_entry(
        "Application", "How are legacy system data stores migrated during system modernization?",
        "Chapter 23: Legacy Systems", "23.2 Data Migration", "Pages 438–441",
        "Migration tools extract legacy records, clean and reformat data against target class schemas, and load records while validating referential integrity.",
        "Data migration extracts legacy records, cleans format inconsistencies, and imports data into modern relational schemas with integrity checks."
    ))
    ex.append(make_entry(
        "Application", "How do design patterns improve communication among software engineers?",
        "Chapter 20: Programming Style", "20.3 Design Patterns", "Pages 406–409",
        "Design patterns provide a shared vocabulary of proven architectural solutions, allowing teams to discuss high-level structures concisely.",
        "Design patterns provide a common professional vocabulary that communicates architectural solutions and trade-offs concisely."
    ))
    ex.append(make_entry(
        "Application", "How is configuration management applied to UML design models?",
        "Chapter 22: Managing Models", "22.2 Configuration Management", "Pages 428–431",
        "Version control systems track model revisions by package, allowing parallel development branches and systematic merge reviews.",
        "Version control tracks models at package granularity, facilitating branch management and parallel team development."
    ))

    # =========================================================================
    # 5. MULTI-STEP REASONING (25 examples)
    # =========================================================================
    ex.append(make_entry(
        "Reasoning", "Why does an association class lose its meaning if one of the connected objects is deleted?",
        "Chapter 4: Advanced Class Modeling", "4.1 Association Classes", "Pages 78–81",
        "An association class cannot exist independently because its identity is derived from the link connecting participating instances; deleting a participant terminates the link.",
        "Because an association class's identity is bound to the link itself, destroying either participating object destroys the link and thus the association class instance."
    ))
    ex.append(make_entry(
        "Reasoning", "Why does polymorphism reduce the need for conditional switch statements in code?",
        "Chapter 1: Introduction", "1.1.3 Polymorphism", "Pages 22–24",
        "With polymorphism, the runtime system automatically selects the correct method based on the object's class, eliminating manual if-else or switch type checking.",
        "Polymorphism shifts method dispatch to the runtime environment, eliminating fragile switch statements on object type tags."
    ))
    ex.append(make_entry(
        "Reasoning", "Why should attributes in a class model not be used to represent associations?",
        "Chapter 3: Class Modeling", "3.2 Associations", "Pages 48–50",
        "Attributes should only represent pure values (strings, numbers). Representing related objects as internal attributes obscures relationships and violates UML separation.",
        "Internal attributes should hold data values rather than object references, keeping associations explicit, visible, and bidirectional."
    ))
    ex.append(make_entry(
        "Reasoning", "Why can an object be in multiple states simultaneously in concurrent statecharts?",
        "Chapter 6: Advanced State Modeling", "6.2 Concurrency", "Pages 133–136",
        "Orthogonal statechart regions represent independent sub-aspects of an object, allowing the object to track distinct concurrent behaviors in parallel.",
        "Orthogonal regions model independent concurrent facets of an object, enabling simultaneous active sub-states."
    ))
    ex.append(make_entry(
        "Reasoning", "Why must use case models remain independent of user interface implementation choices?",
        "Chapter 7: Interaction Modeling", "7.1 Use Case Models", "Pages 149–152",
        "Specifying UI buttons or screens in use cases prematurely restricts design and obscures the actor's essential business goal.",
        "Tying use cases to specific UI buttons prematurely constrains the design and distracts from core functional requirements."
    ))
    ex.append(make_entry(
        "Reasoning", "Why is deep inheritance hierarchy discouraged in class design?",
        "Chapter 15: Class Design", "15.4 Adjusting Inheritance", "Pages 300–303",
        "Overly deep inheritance hierarchies increase cognitive complexity, make method overriding difficult to trace, and create fragile base-class couplings.",
        "Deep hierarchies make code brittle, increase coupling, and complicate tracking overridden method behavior."
    ))
    ex.append(make_entry(
        "Reasoning", "Why is composition preferred over inheritance when building flexible component architectures?",
        "Chapter 15: Class Design", "15.4 Adjusting Inheritance", "Pages 301–304",
        "Composition permits dynamically swapping component implementations at runtime, whereas inheritance fixes relationships at compile time.",
        "Composition allows dynamic runtime replacement of behaviors and avoids exposing superclass internal implementation."
    ))
    ex.append(make_entry(
        "Reasoning", "Why does an empty attribute compartment have different semantics than a missing one?",
        "Chapter 3: Class Modeling", "3.1.5 Class Notation", "Pages 45–46",
        "A missing compartment indicates that attributes have not been specified yet, while an empty compartment explicitly asserts that the class has no attributes.",
        "A missing compartment means details are unspecified or suppressed, while an empty compartment explicitly confirms zero attributes exist."
    ))
    ex.append(make_entry(
        "Reasoning", "Why do sequence diagrams become unreadable when modeling complex loops and branches?",
        "Chapter 7: Interaction Modeling", "7.2 Sequence Models", "Pages 154–157",
        "Sequence diagrams excel at linear chronological scenarios; embedding extensive nested branches and loops clutters lifelines and obscures flow.",
        "Sequence diagrams are optimized for linear chronological interactions; complex branching logic is better handled by activity diagrams."
    ))
    ex.append(make_entry(
        "Reasoning", "Why is database normalization important before implementing relational schemas?",
        "Chapter 19: Databases", "19.2 Database Normalization", "Pages 370–373",
        "Normalization eliminates redundant data, preventing update anomalies where editing an entity in one record leaves stale data in another.",
        "Normalization removes data redundancy, preventing insertion, update, and deletion anomalies across tables."
    ))
    ex.append(make_entry(
        "Reasoning", "Why does C++ require virtual destructors when deleting polymorphic objects through base pointers?",
        "Chapter 18: Implementation Modeling", "18.2 Comparison of C++ and Java", "Pages 338–340",
        "Without a virtual destructor, deleting through a base pointer only invokes the base destructor, causing memory leaks for subclass resources.",
        "A virtual destructor ensures that the runtime calls the derived class's destructor first, cleaning up subclass resources properly."
    ))
    ex.append(make_entry(
        "Reasoning", "Why does automatic garbage collection simplify object-oriented programming?",
        "Chapter 18: Implementation Modeling", "18.2 Comparison of C++ and Java", "Pages 337–339",
        "Garbage collection eliminates dangling pointer bugs and memory leak management, freeing developers to focus on application logic.",
        "Automated garbage collection eliminates dangling pointers and memory leaks, significantly improving software robustness."
    ))
    ex.append(make_entry(
        "Reasoning", "Why must guard conditions be evaluated without side effects?",
        "Chapter 5: State Modeling", "5.3.2 Guard Conditions", "Pages 116–118",
        "A guard condition is a pure boolean test; side effects during evaluation can unpredictably mutate object state before a transition occurs.",
        "Guard conditions must be pure queries without side effects to prevent unexpected state mutation during condition testing."
    ))
    ex.append(make_entry(
        "Reasoning", "Why is bidirectional association traversal more expensive to maintain than unidirectional?",
        "Chapter 15: Class Design", "15.5 Implementing Associations", "Pages 303–306",
        "Bidirectional associations require updating pointer references on both participating objects whenever a link is added, modified, or deleted.",
        "Bidirectional links require keeping two mutual pointers synchronized on every insert and delete, doubling pointer maintenance."
    ))
    ex.append(make_entry(
        "Reasoning", "Why does domain analysis precede application analysis in the textbook process?",
        "Chapter 10: Process Overview", "10.1 Development Stages", "Pages 186–188",
        "Understanding real-world domain rules first provides a stable foundation before designing user interfaces and application-specific controllers.",
        "Building a solid understanding of the domain core first ensures that application-specific UI and controllers rest on a stable foundation."
    ))
    ex.append(make_entry(
        "Reasoning", "Why are circular package dependencies harmful in large systems?",
        "Chapter 22: Managing Models", "22.1 Packages", "Pages 425–428",
        "Circular package dependencies create tight coupling where modifying any package forces rebuilding and re-testing all participating packages.",
        "Circular dependencies couple packages into an unmanageable cycle, making independent compilation, testing, and deployment impossible."
    ))
    ex.append(make_entry(
        "Reasoning", "Why is the client-server pattern less suited for peer-to-peer distributed networks?",
        "Chapter 14: System Design", "14.5 Common Architectural Styles", "Pages 268–271",
        "Client-server relies on a centralized server bottleneck, whereas peer-to-peer systems require symmetric, decentralized communication nodes.",
        "Client-server introduces a centralized bottleneck that does not scale to symmetric, decentralized peer topologies."
    ))
    ex.append(make_entry(
        "Reasoning", "Why does refactoring require automated tests to be effective?",
        "Chapter 15: Class Design", "15.7 Refactoring", "Pages 310–313",
        "Automated regression tests immediately catch unintended behavioral changes introduced while restructuring code.",
        "Comprehensive unit tests ensure that internal code restructuring does not accidentally break existing functional behavior."
    ))
    ex.append(make_entry(
        "Reasoning", "Why is encapsulation considered a prerequisite for information hiding?",
        "Chapter 1: Introduction", "1.1.4 Encapsulation", "Pages 23–25",
        "Without encapsulation mechanisms (classes and visibility scopes), internal implementation details cannot be hidden from external access.",
        "Encapsulation provides the structural barrier that allows internal details to be shielded from external callers."
    ))
    ex.append(make_entry(
        "Reasoning", "Why is a join table required for many-to-many database associations but not for one-to-many?",
        "Chapter 19: Databases", "19.3 Mapping Designs to Relational Schemas", "Pages 374–376",
        "In one-to-many, each child row has a single parent, so a single foreign key suffices. In many-to-many, rows relate to multiple records simultaneously.",
        "A child record in a one-to-many relationship has only one parent foreign key, whereas many-to-many requires a separate matrix of pairings."
    ))
    ex.append(make_entry(
        "Reasoning", "Why do state machines reduce bug density in reactive event-driven systems?",
        "Chapter 5: State Modeling", "5.4 State Modeling Examples", "Pages 121–124",
        "State machines make all valid states, events, and transitions explicit, preventing unexpected handling of asynchronous events in improper states.",
        "Explicit state transitions ensure that every event is handled cleanly according to the current state, preventing illegal state transitions."
    ))
    ex.append(make_entry(
        "Reasoning", "Why should system architecture choices be validated against non-functional requirements?",
        "Chapter 14: System Design", "14.1 Overview of System Design", "Pages 260–263",
        "Architectural decisions directly dictate system throughput, latency, security, and scalability, which cannot be fixed later by tweaking individual classes.",
        "Performance, security, and scalability depend directly on subsystem topology and cannot be retrofitted at the class level."
    ))
    ex.append(make_entry(
        "Reasoning", "Why is iterative prototyping useful when defining complex user interfaces?",
        "Chapter 13: Application Analysis", "13.2 Defining User Interfaces", "Pages 240–243",
        "Prototyping allows real users to test interactive workflows early, exposing usability flaws before backend logic is finalized.",
        "Early UI prototypes reveal ergonomic and workflow flaws through direct user feedback before backend engineering begins."
    ))
    ex.append(make_entry(
        "Reasoning", "Why is multiple inheritance forbidden in Java implementation classes?",
        "Chapter 18: Implementation Modeling", "18.2 Comparison of C++ and Java", "Pages 337–340",
        "Java designers prohibited multiple class inheritance to avoid the diamond problem of duplicate inherited state and method implementation conflicts.",
        "Avoiding multiple implementation inheritance eliminates the diamond problem and simplifies language runtime semantics."
    ))
    ex.append(make_entry(
        "Reasoning", "Why does strict typing improve software safety in large team projects?",
        "Chapter 20: Programming Style", "20.1 Object-Oriented Style", "Pages 398–401",
        "Strict static typing catches mismatched argument types, invalid operations, and null dereferences at compile time before deployment.",
        "Compile-time type checking detects interface mismatches and illegal operations before runtime execution in production."
    ))

    # =========================================================================
    # 6. CONTEXT-DEPENDENT EXTRACTION (30 examples)
    # =========================================================================
    ex.append(make_entry(
        "Context-Extraction", "Based on the provided context, what does an object possess?",
        "Chapter 1: Introduction", "1.1 What Is Object-Orientation?", "Pages 20–21",
        "An object is a concept, abstraction, or thing with sharp boundaries. Every object possesses three core characteristics: identity, state, and behavior.",
        "According to the context, an object possesses identity, state, and behavior."
    ))
    ex.append(make_entry(
        "Context-Extraction", "According to the supplied text, how are participants arranged in a sequence diagram?",
        "Chapter 7: Interaction Modeling", "7.2 Sequence Models", "Pages 153–155",
        "In a sequence diagram, participating objects are arranged horizontally across the top, while vertical lifelines extend downwards representing time.",
        "Based on the context, participants are arranged horizontally across the top of the diagram."
    ))
    ex.append(make_entry(
        "Context-Extraction", "Based on the context, what does a filled diamond represent at an association end?",
        "Chapter 4: Advanced Class Modeling", "4.4.1 Aggregation Versus Association", "Pages 86–88",
        "A solid, filled diamond placed at the whole end of an association explicitly denotes composition with coincident lifetime.",
        "According to the context, a filled diamond represents composition with coincident lifetime."
    ))
    ex.append(make_entry(
        "Context-Extraction", "From the provided passage, what does a hollow diamond denote?",
        "Chapter 4: Advanced Class Modeling", "4.4.1 Aggregation Versus Association", "Pages 86–88",
        "A hollow diamond on an association line indicates aggregation, representing a part-whole relationship where parts may survive independently.",
        "Based on the context, a hollow diamond denotes aggregation with independent part lifetimes."
    ))
    ex.append(make_entry(
        "Context-Extraction", "According to the context, what three compartments are stacked in a class box?",
        "Chapter 3: Class Modeling", "3.1.5 Class Notation", "Pages 44–46",
        "A standard class box contains three stacked compartments: the class name compartment at the top, the attributes list in the middle, and operations at the bottom.",
        "According to the text, the three compartments are class name, attributes list, and operations."
    ))
    ex.append(make_entry(
        "Context-Extraction", "Based on the excerpt, what mechanism does Java use for memory management?",
        "Chapter 18: Implementation Modeling", "18.2 Comparison of C++ and Java", "Pages 337–339",
        "Table 18.1 indicates that Java employs automatic garbage collection to manage heap memory, whereas C++ uses manual allocation via new and delete.",
        "According to the context, Java uses automatic garbage collection for memory management."
    ))
    ex.append(make_entry(
        "Context-Extraction", "What symbol precedes a derived attribute according to the text?",
        "Chapter 4: Advanced Class Modeling", "4.6 Derived Elements", "Pages 92–94",
        "In UML notation, a derived attribute is always preceded by a slash symbol (/), signaling that its value is computed from other attributes.",
        "Based on the provided text, a derived attribute is preceded by a slash (/)."
    ))
    ex.append(make_entry(
        "Context-Extraction", "According to the passage, what does a multiplicity value of 1..* signify?",
        "Chapter 3: Class Modeling", "3.2.1 Multiplicity", "Pages 49–51",
        "Multiplicity 1..* indicates mandatory participation where an instance connects to one or more instances of the associated class.",
        "According to the context, multiplicity 1..* signifies one or more instances."
    ))
    ex.append(make_entry(
        "Context-Extraction", "From the context, what does an omitted attribute compartment signify?",
        "Chapter 3: Class Modeling", "3.1.5 Class Notation", "Pages 45–46",
        "A missing attribute compartment means that attributes are unspecified or hidden, distinct from an empty compartment which means zero attributes exist.",
        "Based on the text, an omitted attribute compartment signifies that attributes are unspecified."
    ))
    ex.append(make_entry(
        "Context-Extraction", "According to the excerpt, how is a many-to-many association stored in a database?",
        "Chapter 19: Databases", "19.3 Mapping Designs to Relational Schemas", "Pages 374–376",
        "To represent a many-to-many association in an RDBMS, the schema must create an independent junction table containing foreign keys to both parent tables.",
        "According to the context, a many-to-many association is stored using an independent junction table."
    ))
    ex.append(make_entry(
        "Context-Extraction", "Based on the text, where do actors reside relative to the system boundary?",
        "Chapter 7: Interaction Modeling", "7.1.1 Actors", "Pages 149–151",
        "Actors reside strictly outside the system boundary, interacting with the system through input and output messages.",
        "Based on the provided text, actors reside strictly outside the system boundary."
    ))
    ex.append(make_entry(
        "Context-Extraction", "According to the context, what triggers a state transition in UML?",
        "Chapter 5: State Modeling", "5.3 Transitions and Conditions", "Pages 115–118",
        "A state transition is triggered by an instantaneous event, provided any associated guard condition evaluates to true.",
        "According to the text, a state transition is triggered by an event, subject to any guard condition."
    ))
    ex.append(make_entry(
        "Context-Extraction", "From the excerpt, what are the three main models used in OO development?",
        "Chapter 2: Modeling as a Design Technique", "2.3 The Three Models", "Pages 35–37",
        "The textbook identifies three models: the class model, the state model, and the interaction model.",
        "Based on the excerpt, the three models are the class model, state model, and interaction model."
    ))
    ex.append(make_entry(
        "Context-Extraction", "According to the passage, what does a dashed line denote in advanced statecharts?",
        "Chapter 6: Advanced State Modeling", "6.2 Concurrency", "Pages 133–136",
        "In a composite statechart, dashed lines partition the state into concurrent orthogonal sub-regions that execute in parallel.",
        "According to the context, dashed lines partition a composite state into concurrent orthogonal regions."
    ))
    ex.append(make_entry(
        "Context-Extraction", "Based on the text, what is a scenario an instance of?",
        "Chapter 7: Interaction Modeling", "7.1.2 Scenarios", "Pages 151–153",
        "A scenario is a specific execution sequence representing a single concrete instance of a use case.",
        "Based on the text, a scenario is an instance of a use case."
    ))
    ex.append(make_entry(
        "Context-Extraction", "According to the context, what does a horizontal arrow signify in sequence diagrams?",
        "Chapter 7: Interaction Modeling", "7.2.1 Sequence Diagrams", "Pages 153–155",
        "A horizontal arrow represents a message sent from one object lifeline to another, initiating an operation call.",
        "According to the context, a horizontal arrow represents a message sent between lifelines."
    ))
    ex.append(make_entry(
        "Context-Extraction", "From the provided passage, what is the role of a candidate key?",
        "Chapter 19: Databases", "19.1.2 Relational Database Concepts", "Pages 368–370",
        "A candidate key is a minimal set of attributes that uniquely identifies each tuple in a relational table.",
        "Based on the passage, a candidate key uniquely identifies each row in a table."
    ))
    ex.append(make_entry(
        "Context-Extraction", "Based on the text, how does time progress in a sequence diagram?",
        "Chapter 7: Interaction Modeling", "7.2.1 Sequence Diagrams", "Pages 153–155",
        "In sequence diagrams, time progresses vertically downwards along the object lifelines.",
        "According to the context, time progresses vertically downwards along lifelines."
    ))
    ex.append(make_entry(
        "Context-Extraction", "According to the excerpt, what is an abstract class incapable of doing?",
        "Chapter 4: Advanced Class Modeling", "4.3 Abstract Classes", "Pages 84–86",
        "An abstract class has no direct instances; it cannot be instantiated directly and exists to define shared subclass structure.",
        "According to the text, an abstract class cannot produce direct instances."
    ))
    ex.append(make_entry(
        "Context-Extraction", "Based on the passage, what does an activity diagram emphasize?",
        "Chapter 8: Advanced Interaction Modeling", "8.1 Activity Models", "Pages 165–168",
        "An activity diagram emphasizes the control flow and sequential transformation of data across compute steps.",
        "Based on the passage, an activity diagram emphasizes control flow and data flow across activities."
    ))
    ex.append(make_entry(
        "Context-Extraction", "According to the context, what does a join bar do in activity diagrams?",
        "Chapter 8: Advanced Interaction Modeling", "8.1 Activity Models", "Pages 168–170",
        "A join bar synchronizes multiple parallel incoming flows before allowing control to proceed to the next activity.",
        "According to the context, a join bar synchronizes multiple parallel flows into one."
    ))
    ex.append(make_entry(
        "Context-Extraction", "From the excerpt, what distinguishes domain analysis from computer implementation?",
        "Chapter 12: Domain Analysis", "12.1 Overview of Domain Analysis", "Pages 200–204",
        "Domain analysis models real-world application concepts strictly independent of computer implementation constructs.",
        "Based on the excerpt, domain analysis models real-world concepts independent of computer constructs."
    ))
    ex.append(make_entry(
        "Context-Extraction", "According to the text, what does an entry action execute upon?",
        "Chapter 6: Advanced State Modeling", "6.1.1 Entry and Exit Actions", "Pages 130–132",
        "An entry action executes automatically upon entry into a state, regardless of which transition led into it.",
        "According to the text, an entry action executes automatically upon entering a state."
    ))
    ex.append(make_entry(
        "Context-Extraction", "Based on the context, what is an operation in contrast to a method?",
        "Chapter 1: Introduction", "1.1.3 Polymorphism", "Pages 22–23",
        "An operation is an abstract specification of behavior, whereas a method is the concrete procedural implementation for a class.",
        "Based on the context, an operation is an abstract specification of behavior."
    ))
    ex.append(make_entry(
        "Context-Extraction", "According to the passage, how do layers partition an architecture?",
        "Chapter 14: System Design", "14.4 Breaking a System into Subsystems", "Pages 264–267",
        "Layers partition a system into hierarchical levels of abstraction arranged from higher-level to lower-level services.",
        "According to the passage, layers partition a system into hierarchical abstraction levels."
    ))
    ex.append(make_entry(
        "Context-Extraction", "From the text, what does a decision diamond evaluate in activity workflows?",
        "Chapter 8: Advanced Interaction Modeling", "8.1 Activity Models", "Pages 167–169",
        "A decision diamond evaluates boolean guard conditions on outgoing edges to select a single execution path.",
        "Based on the text, a decision diamond evaluates boolean guard conditions on outgoing edges."
    ))
    ex.append(make_entry(
        "Context-Extraction", "According to the context, what does C++ use for dynamic method dispatch?",
        "Chapter 18: Implementation Modeling", "18.3 Implementing Method Dispatch", "Pages 340–343",
        "C++ uses virtual method tables (vtables) containing function pointers to resolve dynamic method calls at runtime.",
        "According to the context, C++ uses virtual method tables (vtables) containing function pointers."
    ))
    ex.append(make_entry(
        "Context-Extraction", "Based on the passage, what does an activation bar signify on a lifeline?",
        "Chapter 7: Interaction Modeling", "7.2.1 Sequence Diagrams", "Pages 154–156",
        "An activation bar indicates that an object is actively executing an operation or waiting for a nested call to return.",
        "According to the text, an activation bar indicates that an object is actively executing an operation."
    ))
    ex.append(make_entry(
        "Context-Extraction", "According to the excerpt, what connects an association to a participating class?",
        "Chapter 3: Class Modeling", "3.2.2 Association Ends", "Pages 51–53",
        "An association end is the connection point between an association path and a participating class box.",
        "Based on the excerpt, an association end connects an association to a participating class."
    ))
    ex.append(make_entry(
        "Context-Extraction", "According to the text, what does an include relationship do in use case modeling?",
        "Chapter 7: Interaction Modeling", "7.1.3 Use Case Relationships", "Pages 150–153",
        "An include relationship incorporates shared, reusable behavior from an included use case into a base use case.",
        "According to the context, an include relationship factors out shared behavior into a reusable use case."
    ))

    return ex


def build_sft_dataset_v2(
    tokenizer_path: Path,
    output_pt_path: Path,
    output_json_path: Path,
    max_seq_len: int = 256,
    seed: int = 42,
) -> Dict[str, Any]:
    assert tokenizer_path.exists(), f"Tokenizer not found: {tokenizer_path}"

    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    pad_id = tokenizer.token_to_id("<|pad|>")

    examples = generate_raw_examples()
    total_count = len(examples)
    print(f"Total Raw Examples Generated: {total_count}")

    # Deduplication and quality validation
    questions = [e["question"].strip().lower() for e in examples]
    answers = [e["answer"].strip() for e in examples]

    q_counts = Counter(questions)
    a_counts = Counter(answers)

    dup_questions = {q: c for q, c in q_counts.items() if c > 1}
    dup_answers = {a: c for a, c in a_counts.items() if c > 1}

    assert len(dup_questions) == 0, f"Duplicate questions found: {dup_questions}"
    assert len(dup_answers) == 0, f"Duplicate answers found: {dup_answers}"
    print(f"[PASS] Zero duplicate questions or answers verified.")

    # Category counts
    cat_counts = Counter(e["category"] for e in examples)
    print("\nExamples per Category:")
    for cat, count in sorted(cat_counts.items()):
        print(f"  - {cat:25s}: {count} examples")

    # Format into prompt sequences and build assistant-only loss masks
    input_sequences = []
    target_sequences = []

    for item in examples:
        prompt_text = (
            f"<|system|>\nYou are BookMind, an academic assistant for 'Object-Oriented Modeling and Design with UML'. "
            f"Answer questions using the provided context.<|context|>\n{item['context']}\n"
            f"<|user|>\n{item['question']}\n<|assistant|>\n"
        )
        answer_text = f"{item['answer']} Sources: - {item['citation']}<|eos|>"

        enc_prompt = tokenizer.encode(prompt_text).ids
        enc_answer = tokenizer.encode(answer_text).ids

        full_token_ids = enc_prompt + enc_answer
        # Target token IDs: prompt positions masked with pad_id (0), answer positions retained
        full_target_ids = [pad_id] * len(enc_prompt) + enc_answer

        # Truncate or pad to max_seq_len + 1
        block_len = max_seq_len + 1
        if len(full_token_ids) > block_len:
            full_token_ids = full_token_ids[:block_len]
            full_target_ids = full_target_ids[:block_len]
        else:
            padding_len = block_len - len(full_token_ids)
            full_token_ids = full_token_ids + [pad_id] * padding_len
            full_target_ids = full_target_ids + [pad_id] * padding_len

        # Next-token prediction: input = [:-1], target = [1:]
        inp = full_token_ids[:-1]
        tgt = full_target_ids[1:]

        input_sequences.append(inp)
        target_sequences.append(tgt)

    inputs_t = torch.tensor(input_sequences, dtype=torch.long)
    targets_t = torch.tensor(target_sequences, dtype=torch.long)

    # Train / Val / Test Split: 80% Train, 10% Val, 10% Test
    torch.manual_seed(seed)
    perm = torch.randperm(total_count)

    test_n = max(1, int(total_count * 0.10))
    val_n = max(1, int(total_count * 0.10))
    train_n = total_count - val_n - test_n

    train_idx = perm[:train_n]
    val_idx = perm[train_n:train_n + val_n]
    test_idx = perm[train_n + val_n:]

    train_inputs, train_targets = inputs_t[train_idx], targets_t[train_idx]
    val_inputs, val_targets = inputs_t[val_idx], targets_t[val_idx]
    test_inputs, test_targets = inputs_t[test_idx], targets_t[test_idx]

    test_samples = [examples[i] for i in test_idx.tolist()]
    val_samples = [examples[i] for i in val_idx.tolist()]
    train_samples = [examples[i] for i in train_idx.tolist()]

    payload = {
        "train_inputs": train_inputs,
        "train_targets": train_targets,
        "val_inputs": val_inputs,
        "val_targets": val_targets,
        "test_inputs": test_inputs,
        "test_targets": test_targets,
        "train_samples": train_samples,
        "val_samples": val_samples,
        "test_samples": test_samples,
        "max_seq_len": max_seq_len,
        "pad_id": pad_id,
        "total_samples": total_count,
        "category_counts": dict(cat_counts),
    }

    output_pt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, output_pt_path)

    with open(output_json_path, "w", encoding="utf-8") as f:
        json.dump(examples, f, indent=2)

    print(f"\nSFT Dataset v2 Generated Successfully:")
    print(f"Total Samples    : {total_count}")
    print(f"Train Split      : {train_inputs.shape[0]} samples ({train_inputs.shape[0]/total_count*100:.1f}%)")
    print(f"Val Split        : {val_inputs.shape[0]} samples ({val_inputs.shape[0]/total_count*100:.1f}%)")
    print(f"Test Split       : {test_inputs.shape[0]} samples ({test_inputs.shape[0]/total_count*100:.1f}%)")
    print(f"Saved payload to : {output_pt_path}")
    print(f"Saved JSON to    : {output_json_path}")

    return payload


if __name__ == "__main__":
    base_dir = Path(__file__).resolve().parent.parent
    tok_f = base_dir / "models" / "tokenizer" / "tokenizer.json"
    out_pt = base_dir / "data" / "sft_dataset_v2.pt"
    out_json = base_dir / "data" / "sft_samples_v2.json"

    build_sft_dataset_v2(tok_f, out_pt, out_json)
