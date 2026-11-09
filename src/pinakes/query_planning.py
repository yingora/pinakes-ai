"""Cheap deterministic query planning for adaptive laboratory retrieval.

The planner deliberately avoids an LLM call.  Its output is advisory: retrieval
may escalate to a more capable route when the selected evidence does not cover
the resulting information needs.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from enum import Enum
from pathlib import PurePosixPath

from pinakes.models import Chunk


class QueryRoute(str, Enum):
    FAST = "fast"
    STANDARD = "standard"
    SYNTHESIS = "synthesis"


class AnswerIntent(str, Enum):
    FACTUAL = "factual"
    NUMERICAL = "numerical"
    PERSON = "person"
    RESPONSIBILITY = "responsibility"
    ONBOARDING = "onboarding"
    PROCEDURE = "procedure"
    TROUBLESHOOTING = "troubleshooting"
    HISTORICAL_CAUSAL = "historical_causal"
    PROJECT_STATUS = "project_status"
    COMPARISON = "comparison"
    MULTI_DOCUMENT_SYNTHESIS = "multi_document_synthesis"
    TEMPORAL_LIFECYCLE = "temporal_lifecycle"
    PROCUREMENT = "procurement"


class DocumentClass(str, Enum):
    ONBOARDING = "onboarding"
    START_HERE = "start_here"
    LAB_RULES = "lab_rules"
    PROJECT_OVERVIEW = "project_overview"
    PERSON = "person"
    EQUIPMENT = "equipment"
    PROTOCOL = "protocol"
    RESULT = "result"
    DATASET = "dataset"
    MEETING = "meeting"
    CODE = "code"
    SAFETY = "safety"
    ADMIN = "admin"
    GENERAL = "general"


class NeedKind(str, Enum):
    FACT = "fact"
    NUMERIC_FACT = "numeric_fact"
    IDENTITY = "identity"
    OWNER = "owner"
    OPERATOR = "operator"
    CONTACT = "contact"
    CURRENT_ROLE = "current_role"
    HISTORICAL_ROLE = "historical_role"
    CALIBRATION = "calibration"
    PREPARATION = "preparation"
    PROCEDURE = "procedure"
    KNOWN_FAILURES = "known_failures"
    WARNINGS = "warnings"
    FIRST_STEPS = "first_steps"
    TRAINING = "training"
    ACCESS = "access"
    SAFETY = "safety"
    CAUSE = "cause"
    EVIDENCE = "evidence"
    CURRENT_PRACTICE = "current_practice"
    CURRENT_STATE = "current_state"
    COMPARISON = "comparison"
    PROCUREMENT = "procurement"
    EXACT_FIELD = "exact_field"
    SOFTWARE = "software"


@dataclass(frozen=True)
class InformationNeed:
    """One independently checkable part of a user's question."""

    key: str
    kind: NeedKind
    query: str
    preferred_document_classes: tuple[DocumentClass, ...]
    keywords: tuple[str, ...]
    critical: bool = True
    anchor_keywords: tuple[str, ...] = ()
    focus_keywords: tuple[str, ...] = ()
    scope_keywords: tuple[str, ...] = ()
    retrieval_query: str = ""


@dataclass(frozen=True)
class QueryPlan:
    """Cheap intent, route, and evidence-needs plan for one question."""

    question: str
    intent: AnswerIntent
    initial_route: QueryRoute
    needs: tuple[InformationNeed, ...]
    preferred_document_classes: tuple[DocumentClass, ...]
    expanded_query: str
    graph_helpful: bool
    broad_document_query: bool
    clause_count: int

    @property
    def multi_part(self) -> bool:
        return len(self.needs) > 1


_WORD_RE = re.compile(r"[A-Za-z0-9]+(?:[-_][A-Za-z0-9]+)*")
_CLAUSE_RE = re.compile(r"[?;]|\b(?:and|also|versus|vs\.?|while)\b", re.IGNORECASE)
_SOFTWARE_ARTIFACT = (
    r"(?:repositor(?:y|ies)|repos?|codebases?|packages?|librar(?:y|ies)|modules?|software|"
    r"implementations?|services?|tools?|components?)"
)
_SOFTWARE_FUNCTION_VERB = (
    r"(?:responsible\s+for|handles?|used\s+for|implements?|performs?|controls?|"
    r"runs?|reconstructs?|prepares?)"
)
_STOPWORDS = frozenset(
    {
        "a",
        "about",
        "after",
        "an",
        "and",
        "are",
        "before",
        "do",
        "does",
        "for",
        "from",
        "how",
        "i",
        "in",
        "is",
        "it",
        "me",
        "my",
        "of",
        "on",
        "should",
        "the",
        "this",
        "to",
        "want",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "with",
    }
)

_EXACT_FIELD_QUERIES: tuple[
    tuple[str, tuple[str, ...], tuple[DocumentClass, ...]], ...
] = (
    ("purchase_order", (r"\bpurchase order\b", r"\bpo number\b"), (DocumentClass.EQUIPMENT, DocumentClass.ADMIN)),
    ("purchase_price", (r"\bpurchase price\b", r"\boriginal price\b", r"\bprice paid\b"), (DocumentClass.EQUIPMENT, DocumentClass.ADMIN)),
    ("serial_number", (r"\bserial number\b", r"\bexact serial\b", r"\bserial\b"), (DocumentClass.EQUIPMENT,)),
    ("manufacturer", (r"\bmanufacturer\b", r"\bwho manufactured\b"), (DocumentClass.EQUIPMENT,)),
    ("supplier_part_number", (r"\bsupplier part number\b", r"\bpart number\b"), (DocumentClass.EQUIPMENT,)),
    ("installation_date", (r"\binstallation date\b", r"\bwhen (?:was|were|did)\b.*\binstall", r"\bwhen and where .* installed\b"), (DocumentClass.EQUIPMENT,)),
    ("local_id", (r"\blocal id\b", r"\bequipment id\b"), (DocumentClass.EQUIPMENT,)),
    ("restart_date", (r"\bexact (?:calendar )?date\b.*\brestart", r"\bon what (?:exact )?date\b.*\brestart"), (DocumentClass.PROJECT_OVERVIEW, DocumentClass.MEETING)),
    ("replacement_date", (r"\bon what (?:exact )?date\b.*\breplac", r"\bwhen .*\breplac"), (DocumentClass.EQUIPMENT, DocumentClass.ADMIN)),
    ("fixation_reagent", (r"\bfixation reagent\b", r"\bfixative\b"), (DocumentClass.PROTOCOL, DocumentClass.DATASET)),
    ("concentration", (r"\bconcentration\b",), (DocumentClass.PROTOCOL, DocumentClass.DATASET)),
    ("diagnosis", (r"\bwhat disease\b", r"\bdiagnos(?:e|is)\b"), (DocumentClass.RESULT, DocumentClass.DATASET)),
    ("accuracy", (r"\bwhat accuracy\b", r"\bexact accuracy\b"), (DocumentClass.RESULT, DocumentClass.PROJECT_OVERVIEW)),
    ("employer_institution", (r"\bwhich institution\b.*\bemploy", r"\bcurrent employer\b"), (DocumentClass.PERSON, DocumentClass.ADMIN)),
)


def query_terms(text: str) -> tuple[str, ...]:
    """Return stable content terms used by evidence-coverage heuristics."""

    return tuple(
        dict.fromkeys(
            token
            for token in (match.group(0).casefold() for match in _WORD_RE.finditer(text))
            if len(token) > 1 and token not in _STOPWORDS
        )
    )


class QueryPlanner:
    """Classify a query and derive bounded evidence needs without generation."""

    def plan(self, question: str) -> QueryPlan:
        normalized = " ".join(question.strip().split())
        if not normalized:
            raise ValueError("question cannot be empty")
        lowered = normalized.casefold()
        intent = _answer_intent(lowered)
        needs = _with_atomic_retrieval_queries(
            normalized,
            _information_needs(normalized, lowered, intent),
        )
        clauses = max(1, len(_CLAUSE_RE.findall(normalized)) + 1)
        route = _initial_route(lowered, intent, needs, clauses)
        preferred = tuple(
            dict.fromkeys(
                document_class
                for need in needs
                for document_class in need.preferred_document_classes
            )
        )
        broad = intent is AnswerIntent.ONBOARDING or _contains(
            lowered,
            r"\bwhat should i (?:do|know)\b",
            r"\bhow do i get started\b",
            r"\bi(?:'m| am) new\b",
        )
        expanded = _expanded_query(normalized, intent)
        graph_helpful = intent in {
            AnswerIntent.HISTORICAL_CAUSAL,
            AnswerIntent.COMPARISON,
            AnswerIntent.MULTI_DOCUMENT_SYNTHESIS,
            AnswerIntent.TEMPORAL_LIFECYCLE,
        } or (intent is AnswerIntent.RESPONSIBILITY and len(needs) > 1)
        return QueryPlan(
            question=normalized,
            intent=intent,
            initial_route=route,
            needs=needs,
            preferred_document_classes=preferred,
            expanded_query=expanded,
            graph_helpful=graph_helpful,
            broad_document_query=broad,
            clause_count=clauses,
        )


def infer_document_class(chunk: Chunk) -> DocumentClass:
    """Infer a generic semantic class from path, metadata, title, and headings."""

    path = chunk.source_path.replace("\\", "/").casefold()
    parts = PurePosixPath(path).parts
    section = (parts[0] if parts else chunk.vault_section).casefold()
    title = " ".join(
        [chunk.title, *chunk.heading_path, chunk.doc_type, chunk.vault_section]
    ).casefold()

    if _contains(path + " " + title, r"\bonboard(?:ing)?\b", r"\bnew[- ]starter\b"):
        return DocumentClass.ONBOARDING
    if section.startswith("00-") or _contains(path, r"start[-_ ]here", r"readme(?:\.md)?$"):
        if _contains(title, r"\brules?\b", r"\bpolicy\b"):
            return DocumentClass.LAB_RULES
        return DocumentClass.START_HERE
    if _contains(path + " " + title, r"\bsafety\b", r"laser[-_ ]safety"):
        return DocumentClass.SAFETY
    if section.startswith("10-") or _contains(path, r"(?:^|/)projects?/"):
        if "/results/" in path or _contains(title, r"\bresult\b", r"\baccepted\b", r"\brejected\b"):
            return DocumentClass.RESULT
        return DocumentClass.PROJECT_OVERVIEW
    if section.startswith("20-") or _contains(path, r"(?:^|/)equipment/"):
        return DocumentClass.EQUIPMENT
    if section.startswith("30-") or _contains(path, r"(?:^|/)protocols?/"):
        return DocumentClass.PROTOCOL
    if section.startswith("40-") or _contains(path, r"data[-_ ]catalog", r"datasets?"):
        return DocumentClass.DATASET
    if section.startswith("50-") or _contains(path, r"code[-_ ]index", r"repositories?"):
        return DocumentClass.CODE
    if section.startswith("60-") or _contains(path, r"(?:^|/)meetings?/"):
        return DocumentClass.MEETING
    if section.startswith("70-") or _contains(path, r"(?:^|/)people/"):
        return DocumentClass.PERSON
    if section.startswith("90-") or _contains(path, r"(?:^|/)admin/"):
        return DocumentClass.ADMIN
    return DocumentClass.GENERAL


def _answer_intent(lowered: str) -> AnswerIntent:
    if _contains(lowered, r"\bwho\b") and _contains(lowered, r"\bcurrent\b") and _contains(
        lowered, r"\bhistorical\b", r"\bformer(?:ly)?\b", r"\bprevious(?:ly)?\b"
    ):
        return AnswerIntent.RESPONSIBILITY
    if _contains(
        lowered,
        r"purchase order",
        r"\bpo number\b",
        r"\bpurchase price\b",
        r"\boriginal price\b",
        r"procure(?:ment)?",
    ):
        return AnswerIntent.PROCUREMENT
    if _contains(
        lowered,
        r"\bonboarding\b",
        r"\bnew (?:lab(?:oratory)? )?(?:member|starter)\b",
        r"\bi(?:'m| am) new\b",
        r"\bget started\b",
        r"\bfirst (?:day|week|two weeks|experiment)\b",
    ):
        return AnswerIntent.ONBOARDING
    if _contains(
        lowered,
        r"\bversus\b",
        r"\bvs\.?\b",
        r"\bdiffer(?:s|ent|ence)?\b",
        r"\bdistinguish\b",
        r"\bsame (?:active )?project\b",
    ):
        return AnswerIntent.COMPARISON
    if _contains(lowered, r"\bcurrent (?:state|status|practice)\b", r"\bnow\b.*\b(?:accepted|active|archived)\b"):
        return AnswerIntent.PROJECT_STATUS
    if _contains(lowered, r"\bwhy\b", r"\brejected\b.*\b(?:because|reason|why)\b", r"\bwhat caused\b"):
        return AnswerIntent.HISTORICAL_CAUSAL
    if _contains(lowered, r"\btroubleshoot", r"\bwhat went wrong\b", r"\bdoes not work\b", r"\btoo (?:high|low)\b"):
        return AnswerIntent.TROUBLESHOOTING
    if _contains(lowered, r"\bwhat should (?:i|we) do\b", r"\bhow (?:should|do) (?:i|we)\b", r"\bsteps?\b", r"\bprepare\b"):
        return AnswerIntent.PROCEDURE
    if _asks_software_function(lowered) and not _asks_human_responsibility(lowered):
        return AnswerIntent.FACTUAL
    if _asks_human_responsibility(lowered):
        return AnswerIntent.RESPONSIBILITY
    if _contains(lowered, r"\bwho (?:is|are|owns?|operates?|maintains?|should i ask)\b", r"\bresponsible\b"):
        if _contains(lowered, r"\bwho is [a-z]", r"\bwho are [a-z]") and not _contains(
            lowered, r"\bowner\b", r"\bowns?\b", r"\bresponsible\b", r"\boperat"
        ):
            return AnswerIntent.PERSON
        return AnswerIntent.RESPONSIBILITY
    if _contains(lowered, r"\bwho is\b", r"\bwho are\b"):
        if _contains(lowered, r"\bcurrent\b") and _contains(
            lowered, r"\bhistorical\b", r"\bformer(?:ly)?\b", r"\bprevious(?:ly)?\b"
        ):
            return AnswerIntent.RESPONSIBILITY
        return AnswerIntent.PERSON
    if _contains(lowered, r"\bhow (?:much|many|long|far)\b", r"\bwhat (?:amount|distance|percentage|temperature)\b"):
        return AnswerIntent.NUMERICAL
    if _contains(lowered, r"\bchanged between\b", r"\bmove(?:d)? from\b.*\bto\b", r"\bwhich .* (?:rejected|accepted|current)\b"):
        return AnswerIntent.TEMPORAL_LIFECYCLE
    return AnswerIntent.FACTUAL


def _initial_route(
    lowered: str,
    intent: AnswerIntent,
    needs: tuple[InformationNeed, ...],
    clauses: int,
) -> QueryRoute:
    if intent in {
        AnswerIntent.ONBOARDING,
        AnswerIntent.COMPARISON,
        AnswerIntent.MULTI_DOCUMENT_SYNTHESIS,
    }:
        return QueryRoute.SYNTHESIS
    if intent in {
        AnswerIntent.HISTORICAL_CAUSAL,
        AnswerIntent.PROCEDURE,
        AnswerIntent.TROUBLESHOOTING,
        AnswerIntent.PROJECT_STATUS,
        AnswerIntent.TEMPORAL_LIFECYCLE,
    }:
        return QueryRoute.STANDARD
    if intent is AnswerIntent.PERSON:
        return QueryRoute.FAST
    if len(needs) >= 3 or clauses >= 4:
        return QueryRoute.SYNTHESIS
    if len(needs) > 1:
        return QueryRoute.STANDARD
    if len(query_terms(lowered)) > 18:
        return QueryRoute.STANDARD
    return QueryRoute.FAST


def _information_needs(
    question: str,
    lowered: str,
    intent: AnswerIntent,
) -> tuple[InformationNeed, ...]:
    needs: list[InformationNeed] = []

    def add(
        key: str,
        kind: NeedKind,
        query_suffix: str,
        classes: tuple[DocumentClass, ...],
        *extra_terms: str,
        scope_keywords: tuple[str, ...] = (),
    ) -> None:
        query = f"{question} {query_suffix}".strip()
        focus_keywords = tuple(
            dict.fromkeys((*query_terms(query_suffix), *extra_terms))
        )
        keywords = tuple(
            dict.fromkeys(
                (*query_terms(question), *query_terms(query_suffix), *extra_terms)
            )
        )
        needs.append(
            InformationNeed(
                key,
                kind,
                query,
                classes,
                keywords,
                anchor_keywords=query_terms(question),
                focus_keywords=focus_keywords,
                scope_keywords=scope_keywords,
            )
        )

    exact_fields = _requested_exact_fields(lowered)
    for key, classes in exact_fields:
        add(
            f"exact_{key}",
            NeedKind.PROCUREMENT if key.startswith("purchase_") else NeedKind.EXACT_FIELD,
            f"explicit field {key.replace('_', ' ')}",
            classes,
            key.replace("_", " "),
        )
    if exact_fields and intent in {
        AnswerIntent.FACTUAL,
        AnswerIntent.NUMERICAL,
        AnswerIntent.PROCUREMENT,
    }:
        return tuple(needs)

    software_functions = _software_function_requests(question)
    if software_functions:
        scope_keywords = _software_scope_keywords(
            tuple(function for _, function, _ in software_functions)
        )
        for key, function, focus_phrase in software_functions:
            add(
                key,
                NeedKind.SOFTWARE,
                f"software repository function {function} responsible handles implements role",
                (DocumentClass.CODE,),
                function,
                *query_terms(focus_phrase),
                scope_keywords=scope_keywords,
            )
        if _asks_human_responsibility(lowered):
            if _contains(lowered, r"\bowns?\b", r"\bowner\b"):
                add(
                    "owner",
                    NeedKind.OWNER,
                    "human owner responsible person contact",
                    (DocumentClass.PERSON, DocumentClass.PROJECT_OVERVIEW, DocumentClass.CODE),
                )
            elif _contains(lowered, r"\bmaintains?\b", r"\bmaintainer\b"):
                add(
                    "maintainer",
                    NeedKind.CONTACT,
                    "human maintainer responsible person contact",
                    (DocumentClass.PERSON, DocumentClass.CODE, DocumentClass.PROJECT_OVERVIEW),
                )
            else:
                add(
                    "contact",
                    NeedKind.CONTACT,
                    "human responsible person contact owner",
                    (DocumentClass.PERSON, DocumentClass.PROJECT_OVERVIEW, DocumentClass.CODE),
                )
        return tuple(needs)

    if intent is AnswerIntent.ONBOARDING:
        if _contains(lowered, r"\bresult (?:is )?(?:truly )?finished\b", r"\bconsider.*\bfinished\b"):
            add(
                "finished_result",
                NeedKind.FACT,
                "finished laboratory result regenerated cataloged data known code commit",
                (DocumentClass.ONBOARDING,),
                "only the third",
                "regenerated",
                "cataloged data",
                "known code commit",
            )
            return tuple(needs)
        if _contains(lowered, r"\bfirst two weeks\b", r"\bweeks? 1 (?:and|&) 2\b"):
            add(
                "initial_setup",
                NeedKind.ACCESS,
                "week 0 initial setup accounts email badge access laser safety",
                (DocumentClass.ONBOARDING, DocumentClass.START_HERE),
                "week 0",
                "institutional account",
                "badge access",
            )
            add(
                "orientation",
                NeedKind.FIRST_STEPS,
                "first week local orientation buddy emergency stops setup walkthrough",
                (DocumentClass.ONBOARDING,),
                "local orientation",
                "emergency stop",
                "walkthrough",
            )
            add(
                "equipment_preparation",
                NeedKind.TRAINING,
                "supervised equipment preparation safety before working alone",
                (DocumentClass.ONBOARDING, DocumentClass.SAFETY),
                "current member watching",
                "do not start",
            )
            add(
                "week_1_milestone",
                NeedKind.FIRST_STEPS,
                "end of week 1 harmless test acquisition current member watching",
                (DocumentClass.ONBOARDING,),
                "end of week 1",
                "harmless test acquisition",
            )
            add(
                "week_2_milestone",
                NeedKind.FIRST_STEPS,
                "end of week 2 reproduce accepted figure shared data dependency",
                (DocumentClass.ONBOARDING,),
                "end of week 2",
                "accepted figure",
                "shared data",
            )
            return tuple(needs)
        add("first_steps", NeedKind.FIRST_STEPS, "onboarding first steps start here", (DocumentClass.ONBOARDING, DocumentClass.START_HERE))
        add("training", NeedKind.TRAINING, "required training supervision first experiment", (DocumentClass.ONBOARDING, DocumentClass.LAB_RULES, DocumentClass.SAFETY))
        add("access", NeedKind.ACCESS, "access accounts permissions contacts", (DocumentClass.ONBOARDING, DocumentClass.START_HERE, DocumentClass.ADMIN))
        add("safety", NeedKind.SAFETY, "laboratory safety rules before work", (DocumentClass.SAFETY, DocumentClass.LAB_RULES, DocumentClass.ONBOARDING))
        add("common_mistakes", NeedKind.WARNINGS, "common first week mistakes warnings", (DocumentClass.ONBOARDING, DocumentClass.LAB_RULES))
        return tuple(needs)

    if intent is AnswerIntent.RESPONSIBILITY and not _contains(
        lowered,
        r"\bwho should (?:i|we) ask\b",
        r"\bcontact\b",
    ):
        if _contains(lowered, r"\bcurrent\b") and _contains(
            lowered, r"\bhistorical\b", r"\bformer(?:ly)?\b", r"\bprevious(?:ly)?\b"
        ):
            add(
                "current_role",
                NeedKind.CURRENT_ROLE,
                "current expert current role responsible person",
                (DocumentClass.EQUIPMENT, DocumentClass.PERSON, DocumentClass.PROJECT_OVERVIEW),
                "current expert",
            )
            add(
                "historical_role",
                NeedKind.HISTORICAL_ROLE,
                "historical former previous expert role responsible person",
                (DocumentClass.EQUIPMENT, DocumentClass.PERSON, DocumentClass.PROJECT_OVERVIEW),
                "historical expert",
            )
            return tuple(needs)
        if _contains(lowered, r"\bowns?\b", r"\bowner\b"):
            add("owner", NeedKind.OWNER, "owner ownership responsible person", (DocumentClass.PROJECT_OVERVIEW, DocumentClass.EQUIPMENT, DocumentClass.PROTOCOL, DocumentClass.PERSON))
        if _contains(lowered, r"\boperat", r"\brun(?:ning)?\b"):
            add("operator", NeedKind.OPERATOR, "routine operator acquisition run-level responsibility", (DocumentClass.PERSON, DocumentClass.PROJECT_OVERVIEW, DocumentClass.EQUIPMENT))
        if _contains(lowered, r"\bcalibrat"):
            add("calibration_owner", NeedKind.CALIBRATION, "optical geometry flat-field calibration owner responsibility", (DocumentClass.PERSON, DocumentClass.PROTOCOL, DocumentClass.PROJECT_OVERVIEW))
        if not needs:
            add("responsibility", NeedKind.CONTACT, "responsible person role contact", (DocumentClass.PERSON, DocumentClass.PROJECT_OVERVIEW, DocumentClass.EQUIPMENT, DocumentClass.PROTOCOL))
        return tuple(needs)

    asks_contact = _contains(lowered, r"\bwho should (?:i|we) ask\b", r"\bcontact\b")
    asks_calibration = _contains(lowered, r"\bcalibrat")
    asks_mistakes = _contains(lowered, r"\bmistakes?\b", r"\bavoid\b", r"\bwarnings?\b")
    first_run = _contains(lowered, r"\bfirst\b.*\b(?:run|acquisition|experiment)\b", r"\bprepare\b")
    if asks_contact:
        add(
            "contact",
            NeedKind.OPERATOR if first_run else NeedKind.CONTACT,
            "responsible operator contact acquisition run checks person profile",
            (DocumentClass.PERSON, DocumentClass.PROJECT_OVERVIEW),
        )
    if asks_calibration:
        add("calibration", NeedKind.CALIBRATION, "calibration requirements geometry stage dark independent empty field flat field responsibility", (DocumentClass.PROTOCOL, DocumentClass.PERSON, DocumentClass.EQUIPMENT))
        if asks_contact:
            add(
                "calibration_contact",
                NeedKind.CONTACT,
                "calibration responsible person geometry flat field owner profile",
                (DocumentClass.PERSON,),
            )
    if first_run:
        add("preparation", NeedKind.PREPARATION, "acquisition preparation prerequisites before run ordered height profile acquisition computer", (DocumentClass.PROTOCOL, DocumentClass.ONBOARDING, DocumentClass.EQUIPMENT))
    if asks_mistakes:
        add("known_failures", NeedKind.KNOWN_FAILURES, "known failure modes rejected runs operational warnings", (DocumentClass.RESULT, DocumentClass.PROTOCOL, DocumentClass.EQUIPMENT), "failure", "rejected")
        add("warnings", NeedKind.WARNINGS, "mistakes avoid warnings reject stop reconstruction during acquisition sample drying", (DocumentClass.PROTOCOL, DocumentClass.EQUIPMENT, DocumentClass.RESULT), "do not", "never", "must not", "acquisition PC", "direction reversal")
        if first_run:
            add(
                "stage_motion_warning",
                NeedKind.WARNINGS,
                "height stage direction reversal backlash lost motion overshoot re-home",
                (DocumentClass.EQUIPMENT,),
            )
    if asks_contact and asks_calibration and first_run:
        add("onboarding_constraints", NeedKind.TRAINING, "first run supervision onboarding constraints", (DocumentClass.ONBOARDING, DocumentClass.LAB_RULES))

    if needs:
        return tuple(needs)

    if intent is AnswerIntent.HISTORICAL_CAUSAL:
        # Decompose generically; do not encode a research case's numeric
        # settings or hypothesized physical causes in the runtime planner.
        add("cause", NeedKind.CAUSE, "cause reason rejected confounded failure", (DocumentClass.RESULT, DocumentClass.DATASET, DocumentClass.MEETING))
        add("observed_evidence", NeedKind.EVIDENCE, "measured evidence observations result", (DocumentClass.DATASET, DocumentClass.RESULT))
        add("current_practice", NeedKind.CURRENT_PRACTICE, "consequence current accepted practice protocol", (DocumentClass.RESULT, DocumentClass.PROTOCOL, DocumentClass.PROJECT_OVERVIEW))
    elif intent is AnswerIntent.COMPARISON:
        add("distinction", NeedKind.COMPARISON, "distinguish scope goal relationship", (DocumentClass.PROJECT_OVERVIEW, DocumentClass.RESULT))
        add("current_states", NeedKind.CURRENT_STATE, "current status state active archived accepted", (DocumentClass.PROJECT_OVERVIEW, DocumentClass.RESULT, DocumentClass.MEETING))
        add("project_people", NeedKind.CONTACT, "people owner operator personnel", (DocumentClass.PROJECT_OVERVIEW,))
    elif intent in {AnswerIntent.PROJECT_STATUS, AnswerIntent.TEMPORAL_LIFECYCLE}:
        add("current_state", NeedKind.CURRENT_STATE, "current accepted active archived status", (DocumentClass.PROJECT_OVERVIEW, DocumentClass.RESULT, DocumentClass.MEETING))
        if _contains(lowered, r"\bchanged\b", r"\bbetween\b", r"\brejected\b"):
            add("transition", NeedKind.CAUSE, "historical change rejected accepted reason", (DocumentClass.RESULT, DocumentClass.MEETING, DocumentClass.PROTOCOL))
    elif intent is AnswerIntent.PERSON:
        add("identity", NeedKind.IDENTITY, "person identity name title role", (DocumentClass.PERSON,))
        add("project_affiliations", NeedKind.IDENTITY, "project owner owns affiliations projects", (DocumentClass.PERSON, DocumentClass.PROJECT_OVERVIEW))
    elif intent is AnswerIntent.PROCEDURE:
        add("procedure", NeedKind.PROCEDURE, "procedure required actions ordered steps", (DocumentClass.PROTOCOL, DocumentClass.EQUIPMENT, DocumentClass.ONBOARDING))
    elif intent is AnswerIntent.TROUBLESHOOTING:
        add("cause", NeedKind.CAUSE, "problem documented cause threshold failure", (DocumentClass.PROTOCOL, DocumentClass.EQUIPMENT, DocumentClass.RESULT))
        add("action", NeedKind.PROCEDURE, "corrective action stop inspect repeat reject", (DocumentClass.PROTOCOL, DocumentClass.EQUIPMENT))
    elif intent is AnswerIntent.PROCUREMENT:
        add("procurement", NeedKind.PROCUREMENT, "purchase order PO procurement identifier", (DocumentClass.EQUIPMENT, DocumentClass.ADMIN))
    elif intent is AnswerIntent.NUMERICAL:
        add("numeric_fact", NeedKind.NUMERIC_FACT, "numeric value measurement units", (DocumentClass.EQUIPMENT, DocumentClass.PROTOCOL, DocumentClass.RESULT, DocumentClass.DATASET))
    else:
        kind = NeedKind.SOFTWARE if _contains(lowered, r"\brepositor", r"\bcode\b", r"\bsoftware\b") else NeedKind.FACT
        classes = (DocumentClass.CODE,) if kind is NeedKind.SOFTWARE else (
            DocumentClass.PROJECT_OVERVIEW,
            DocumentClass.EQUIPMENT,
            DocumentClass.PROTOCOL,
            DocumentClass.RESULT,
            DocumentClass.DATASET,
            DocumentClass.PERSON,
        )
        add("requested_fact", kind, "direct requested fact", classes, *query_terms(question))
    return tuple(needs)


def _expanded_query(question: str, intent: AnswerIntent) -> str:
    expansions = {
        AnswerIntent.ONBOARDING: "onboarding start here first day first week training safety access common mistakes",
        AnswerIntent.HISTORICAL_CAUSAL: "cause rejected evidence consequence current practice",
        AnswerIntent.PROCEDURE: "protocol procedure required steps warning",
        AnswerIntent.TROUBLESHOOTING: "documented cause corrective action warning threshold",
        AnswerIntent.RESPONSIBILITY: "owner operator responsible role",
        AnswerIntent.COMPARISON: "scope distinction current status relationship people",
        AnswerIntent.PROJECT_STATUS: "current status active accepted archived",
    }
    suffix = expansions.get(intent)
    return f"{question} {suffix}" if suffix else question


def _requested_exact_fields(
    lowered: str,
) -> tuple[tuple[str, tuple[DocumentClass, ...]], ...]:
    return tuple(
        (key, classes)
        for key, patterns, classes in _EXACT_FIELD_QUERIES
        if any(re.search(pattern, lowered, re.IGNORECASE) for pattern in patterns)
    )


def _asks_software_function(lowered: str) -> bool:
    """Identify responsibility whose grammatical subject is software."""

    if re.search(rf"\b{_SOFTWARE_ARTIFACT}\b", lowered) is None:
        return False
    return _contains(
        lowered,
        rf"\b{_SOFTWARE_ARTIFACT}\b[^?;.]*\b{_SOFTWARE_FUNCTION_VERB}\b",
        rf"\bwhat role (?:does|do)\b[^?;.]*\b{_SOFTWARE_ARTIFACT}\b[^?;.]*\bplay\b",
        rf"\bwhich\b[^?;.]*\b{_SOFTWARE_ARTIFACT}\b[^?;.]*\b(?:for|function|role)\b",
    )


def _asks_human_responsibility(lowered: str) -> bool:
    """Return whether a clause explicitly asks for a human owner/contact."""

    return _contains(
        lowered,
        r"\bwho\b[^?;.]*\b(?:responsible|owns?|owner|maintains?|operates?|contact|ask)\b",
        r"\bwho should (?:i|we) contact\b",
        r"\bwhich person\b[^?;.]*\b(?:responsible|owns?|maintains?|operates?)\b",
        r"\b(?:person|human)\s+(?:owner|maintainer|contact)\b",
    )


def _software_function_requests(question: str) -> tuple[tuple[str, str, str], ...]:
    """Extract atomic software-function obligations from generic query syntax."""

    lowered = question.casefold()
    if not _asks_software_function(lowered):
        return ()

    functions: list[tuple[str, str]] = []
    used_for = re.search(
        rf"\b{_SOFTWARE_ARTIFACT}\b\s+(?:are\s+|is\s+)?used\s+for\s+([^?;.]+)",
        question,
        re.IGNORECASE,
    )
    if used_for is not None:
        functions.extend(
            (function, function)
            for function in _split_function_list(used_for.group(1))
        )
    else:
        software_context = False
        for clause in re.split(r"\s*(?:,|;|\?|\band\b)\s*", question, flags=re.IGNORECASE):
            normalized = " ".join(clause.split())
            if not normalized:
                continue
            if re.search(rf"\b{_SOFTWARE_ARTIFACT}\b", normalized, re.IGNORECASE):
                software_context = True
            if not software_context or _asks_human_responsibility(normalized.casefold()):
                continue
            match = re.search(
                rf"\b(?P<verb>{_SOFTWARE_FUNCTION_VERB})\b\s+(?P<object>.+)$",
                normalized,
                re.IGNORECASE,
            )
            if match is not None:
                focus_phrase = _clean_function_phrase(match.group("object"))
                function = _clean_function_phrase(
                    focus_phrase,
                    verb=match.group("verb"),
                )
                if function:
                    functions.append((function, focus_phrase))

    if not functions and _contains(
        lowered,
        rf"\b{_SOFTWARE_ARTIFACT}\b[^?;.]*\bresponsible\s+for\b",
        rf"\bwhat role (?:does|do)\b[^?;.]*\b{_SOFTWARE_ARTIFACT}\b[^?;.]*\bplay\b",
    ):
        functions.append(("software function and role", "software function and role"))

    requests: list[tuple[str, str, str]] = []
    used_keys: set[str] = set()
    for index, (function, focus_phrase) in enumerate(dict.fromkeys(functions), 1):
        slug_terms = query_terms(function)
        base = "_".join(slug_terms[:6]) or "role"
        key = f"{base}_software"
        if key in used_keys:
            key = f"{base}_{index}_software"
        used_keys.add(key)
        requests.append((key, function, focus_phrase))
    return tuple(requests)


def _split_function_list(value: str) -> tuple[str, ...]:
    cleaned = re.sub(r"\b(?:explain|describe)\b.*$", "", value, flags=re.IGNORECASE)
    if "," in cleaned:
        parts = re.split(r"\s*,\s*(?:and\s+)?", cleaned)
    else:
        parts = [cleaned]
    return tuple(
        function
        for part in parts
        if (function := _clean_function_phrase(part))
    )


def _clean_function_phrase(value: str, *, verb: str | None = None) -> str:
    cleaned = " ".join(value.strip(" ,.?\t\n").split())
    cleaned = re.sub(r"^(?:which|what)\s+", "", cleaned, flags=re.IGNORECASE)
    normalized_verb = " ".join((verb or "").casefold().split())
    if normalized_verb.startswith("reconstruct"):
        return "reconstruction"
    if normalized_verb.startswith("prepar"):
        terms = query_terms(cleaned)
        subject = "model" if {"model", "models"} & set(terms) else " ".join(terms)
        return f"{subject} preparation".strip()
    return cleaned


_GENERIC_SOFTWARE_FOCUS = frozenset(
    {
        "function",
        "handles",
        "implements",
        "repository",
        "responsible",
        "role",
        "software",
    }
)

_KIND_RETRIEVAL_CUES: dict[NeedKind, tuple[str, ...]] = {
    NeedKind.IDENTITY: ("profile", "biography"),
}


def _software_scope_keywords(functions: tuple[str, ...]) -> tuple[str, ...]:
    """Extract a reusable named scope without knowing any domain vocabulary."""

    if not functions:
        return ()
    first = functions[0]
    values = []
    for match in re.finditer(r"\b[A-Z][A-Za-z0-9_-]*\b", first):
        token = match.group(0)
        if token.casefold() not in {"a", "an", "the"}:
            values.append(token)
    return tuple(dict.fromkeys(values))


def _with_atomic_retrieval_queries(
    question: str,
    needs: tuple[InformationNeed, ...],
) -> tuple[InformationNeed, ...]:
    """Project semantic needs into compact deterministic retrieval text."""

    clauses = tuple(
        value
        for value in (
            " ".join(part.split())
            for part in re.split(
                r"\s*(?:,|;|\?|\band\b|\bwhile\b|\bbut\b)\s*",
                question,
                flags=re.IGNORECASE,
            )
        )
        if value
    ) or (question,)
    projected = []
    for need in needs:
        focus_terms = tuple(
            dict.fromkeys(
                token
                for value in need.focus_keywords
                for token in query_terms(value)
            )
        )
        if need.kind is NeedKind.SOFTWARE:
            focus_specific = tuple(
                token
                for token in focus_terms
                if token not in _GENERIC_SOFTWARE_FOCUS
                and token.casefold() not in {
                    value.casefold() for value in need.scope_keywords
                }
            )
            key_specific = tuple(
                token
                for token in query_terms(
                    need.key.removesuffix("_software").replace("_", " ")
                )
                if token not in _GENERIC_SOFTWARE_FOCUS
                and token.casefold() not in {
                    value.casefold() for value in need.scope_keywords
                }
            )
            specific = key_specific or focus_specific
            terms = (*need.scope_keywords, *specific, "software")
        else:
            focus_set = set(focus_terms) | set(query_terms(need.key))
            clause = question if len(needs) == 1 else max(
                clauses,
                key=lambda value: (
                    len(focus_set & set(query_terms(value))),
                    -len(query_terms(value)),
                ),
            )
            class_terms = tuple(
                document_class.value.replace("_", " ")
                for document_class in need.preferred_document_classes
                if document_class
                in {
                    DocumentClass.ONBOARDING,
                    DocumentClass.PERSON,
                    DocumentClass.PROTOCOL,
                    DocumentClass.EQUIPMENT,
                    DocumentClass.CODE,
                }
            )
            terms = (
                *need.scope_keywords,
                *query_terms(clause),
                *focus_terms,
                need.kind.value.replace("_", " "),
                *_KIND_RETRIEVAL_CUES.get(need.kind, ()),
                *class_terms,
            )
        retrieval_query = " ".join(
            dict.fromkeys(value.strip() for value in terms if value.strip())
        )
        projected.append(replace(need, retrieval_query=retrieval_query))
    return tuple(projected)


def _contains(text: str, *patterns: str) -> bool:
    return any(re.search(pattern, text, re.IGNORECASE) is not None for pattern in patterns)


__all__ = [
    "AnswerIntent",
    "DocumentClass",
    "InformationNeed",
    "NeedKind",
    "QueryPlan",
    "QueryPlanner",
    "QueryRoute",
    "infer_document_class",
    "query_terms",
]
