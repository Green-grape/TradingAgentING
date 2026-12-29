"""Validate financial statement candidates against the original filing facts.

The presentation network identifies the statement and the calculation network
establishes relationships. Standardization is used for candidate discovery.
All amounts come from explicitly matched facts in the filing's own context.
"""

import re
from collections import defaultdict
from dataclasses import dataclass, replace
from datetime import date
from math import isfinite

from edgar.xbrl.core import unit_currency_measure

RELATED_PARTIES = "us-gaap:RelatedPartyTransactionsByRelatedPartyAxis"
PARTY_MEMBERS = {"us-gaap:RelatedPartyMember", "us-gaap:NonrelatedPartyMember"}

REVENUE_TAGS = {
    "Revenues",
    "RevenueFromContractWithCustomerExcludingAssessedTax",
    "SalesRevenueNet",
    "RegulatedAndUnregulatedOperatingRevenue",
    "RevenuesNetOfInterestExpense",
}
DA_TAGS = {
    "DepreciationDepletionAndAmortization",
    "DepreciationAndAmortization",
    "DepreciationDepletionAndAmortizationPropertyPlantAndEquipment",
    "OtherDepreciationAndAmortization",
}
CASH_TAGS = {"CashAndCashEquivalentsAtCarryingValue", "Cash"}
COMBINED_CASH = "CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents"
TOTAL_DEBT = {"DebtAndCapitalLeaseObligations", "DebtLongtermAndShorttermCombinedAmount"}
CURRENT_DEBT = {
    "DebtCurrent",
    "LongTermDebtCurrent",
    "LongTermDebtAndFinanceLeaseObligationsCurrent",
    "LongTermDebtAndCapitalLeaseObligationsCurrent",
    "FinanceLeaseLiabilityCurrent",
}
NONCURRENT_DEBT = {
    "LongTermDebtNoncurrent",
    "LongTermDebtAndFinanceLeaseObligationsNoncurrent",
    "LongTermDebtAndCapitalLeaseObligationsNoncurrent",
    "FinanceLeaseLiabilityNoncurrent",
}
SHORT_DEBT = {
    "ShortTermBorrowings",
    "ShortTermDebtCurrent",
    "CommercialPaper",
    "OtherShortTermBorrowings",
    "NotesAndLoansPayable",
}
AMBIGUOUS_DEBT = {
    "LongTermDebt",
    "LongTermDebtAndFinanceLeaseObligations",
    "LongTermDebtAndCapitalLeaseObligations",
    "LongTermDebtAndCapitalLeaseObligationsIncludingCurrentMaturities",
}
DEBT_TAGS = (
    TOTAL_DEBT
    | CURRENT_DEBT
    | NONCURRENT_DEBT
    | SHORT_DEBT
    | AMBIGUOUS_DEBT
    | {
        "SecuredDebt",
        "UnsecuredDebt",
        "LineOfCredit",
        "UnsecuredLongTermDebt",
        "LinesOfCreditCurrent",
        "LinesOfCreditNoncurrent",
    }
)
PRETAX_TAGS = {
    "IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest",
    "IncomeLossFromContinuingOperationsBeforeIncomeTaxesMinorityInterestAndIncomeLossFromEquityMethodInvestments",
}
NONOPERATING_TAGS = {
    "InterestExpense",
    "InterestExpenseBorrowings",
    "InterestAndDebtExpense",
    "InterestIncomeExpenseNonoperatingNet",
    "InterestAndInvestmentIncome",
    "NonoperatingIncomeExpense",
    "OtherNonoperatingIncomeExpense",
    "IncomeLossFromEquityMethodInvestments",
}
OPERATING_TAGS = (
    REVENUE_TAGS
    | DA_TAGS
    | {
        "GrossProfit",
        "CostOfRevenue",
        "CostOfGoodsAndServicesSold",
        "CostOfGoodsSold",
        "OperatingExpenses",
        "OperatingCostsAndExpenses",
        "OtherOperatingIncomeExpenseNet",
        "SellingGeneralAndAdministrativeExpense",
        "GeneralAndAdministrativeExpense",
        "ResearchAndDevelopmentExpense",
        "ResearchAndDevelopmentExpenseExcludingAcquiredInProcessCost",
        "ResearchAndDevelopmentAssetAcquiredOtherThanThroughBusinessCombinationWrittenOff",
        "RestructuringSettlementAndImpairmentProvisions",
        "RestructuringCharges",
        "MarketingAndAdvertisingExpense",
        "AdvertisingExpense",
        "AmortizationOfIntangibleAssets",
    }
)

DEBT_LABEL = re.compile(
    r"(?i)\b(?:debt|borrowings?|commercial paper|notes payable|loans payable|"
    r"loans and notes payable|financ(?:e|ing) lease liabilities|credit facilit\w*|"
    r"mortgages? payable)\b"
)
REVENUE_LABEL = re.compile(
    r"(?i)^(?:total )?(?:net )?(?:operating )?(?:revenues?|sales)(?:,? net|,? net of interest expense)?$"
)
DA_LABEL = re.compile(
    r"(?i)^depreciation(?:,? (?:depletion,? and |and )?amortization|, amortization and depletion)(?: expense)?$"
)
CASH_LABEL = re.compile(
    r"(?i)^cash(?: and (?:cash )?equivalents)?(?:, (?:principally )?at (?:estimated )?fair value)?$"
)
TERM_TOTAL_CAPTION = re.compile(
    r"(?i)(?:total )?long[- ]term (?:debt|borrowings)(?:,? (?:total|carrying (?:value|amount)))?|"
    r"net carrying amount|long[- ]term debt and finance leases"
)
RESTRICTED_CASH_TAGS = {
    "RestrictedCashAndCashEquivalents",
    "RestrictedCashAndCashEquivalentsAtCarryingValue",
    "RestrictedCashAndCashEquivalentsCurrent",
    "RestrictedCashAndCashEquivalentsNoncurrent",
}
PAPER_AXES = {
    "us-gaap:DebtInstrumentAxis",
    "us-gaap:LongtermDebtTypeAxis",
    "us-gaap:ShortTermDebtTypeAxis",
    "us-gaap:FairValueByMeasurementBasisAxis",
}


@dataclass(frozen=True)
class Amount:
    value: float
    unit: str
    start: date | None
    end: date
    concept: str
    role: str
    contexts: tuple[str, ...]
    terms: tuple[str, ...]
    scope: str = ""
    strategy: str = ""

    @property
    def source(self):
        return f"{self.concept} [role={self.role}; " + "; ".join(self.terms) + "]"


@dataclass(frozen=True)
class Row:
    concept: str
    label: str
    standard: str
    role: str
    index: int
    values: dict
    decimals: dict

    @property
    def tag(self):
        return self.concept.split(":", 1)[-1]


def _qname(value):
    return value.replace("_", ":", 1) if ":" not in value else value


def _label(value):
    # Parenthetical note references are not part of the caption.
    return re.sub(
        r"\s*\((?:note |including sales to related parties, see note )[^)]+\)\s*$",
        "",
        " ".join(value.split()),
        flags=re.I,
    )


def _period(key):
    parts = key.split("_")
    try:
        if parts[0] == "instant" and len(parts) == 2:
            return None, date.fromisoformat(parts[1])
        if parts[0] == "duration" and len(parts) == 3:
            return date.fromisoformat(parts[1]), date.fromisoformat(parts[2])
    except ValueError:
        return None
    return None


def rounding_interval(value, decimals):
    if decimals is None or str(decimals).upper() == "INF":
        return value, value
    try:
        width = 0.5 * 10 ** (-int(decimals))
    except (ValueError, TypeError, OverflowError):
        return value, value
    return value - width, value + width


def _combine(terms, concept, role, scope="", weights=None):
    weights = weights or (1,) * len(terms)
    if not terms or len({(a.unit, a.start, a.end) for a in terms}) != 1:
        return None
    # Two routes to the same raw fact must never be added together.
    inputs = [ctx for a in terms for ctx in a.contexts]
    if len(set(inputs)) != len(inputs):
        return None
    first = terms[0]
    return Amount(
        sum(a.value * w for a, w in zip(terms, weights, strict=True)),
        first.unit,
        first.start,
        first.end,
        concept,
        role,
        tuple(inputs),
        tuple(f"{w:+g} * {term}" for a, w in zip(terms, weights, strict=True) for term in a.terms),
        scope,
    )


class FilingStatements:
    def __init__(self, xbrl, filing, cik):
        self.filing = filing
        self.rows = {}
        self.parents = defaultdict(dict)
        self.axes = {}
        self.members = {}
        self.presentation_parents = {}
        self.raw = defaultdict(list)
        self.notes = {}
        presentation = getattr(xbrl, "presentation_trees", {})
        for name in ("BalanceSheet", "IncomeStatement", "CashFlowStatement"):
            statement = xbrl.get_statement_by_type(name) or {}
            role = statement.get("role", "")
            rows = statement.get("data", [])
            if hasattr(xbrl, "standardization"):
                rows = xbrl.standardization.standardize_statement_data(
                    [dict(row) for row in rows], name
                )
            self.rows[name] = self._rows(rows, role, presentation.get(role))
            self._relationships(xbrl, role)
        note_tags = DEBT_TAGS | {
            "NotesPayable",
            "DebtInstrumentCarryingAmount",
            "DebtInstrumentUnamortizedDiscountPremiumAndDebtIssuanceCostsNet",
            "UnamortizedDebtIssuanceExpense",
            "DeferredFinanceCostsNet",
            "FinanceLeaseLiability",
            "OperatingLeaseLiability",
            "FinanceLeaseLiabilityStatementOfFinancialPositionExtensibleList",
            "FinanceLeaseLiabilityCurrentStatementOfFinancialPositionExtensibleList",
            "FinanceLeaseLiabilityNoncurrentStatementOfFinancialPositionExtensibleList",
        }
        for role, tree in presentation.items():
            instrument_classification = re.search(
                r"(?i)financialinstruments.*classificationdetails$", role
            )
            accepted_tags = (
                {"CommercialPaper", "LongTermDebt"} if instrument_classification else note_tags
            )
            if not instrument_classification and not re.search(
                r"(?i)debt|borrow|creditarrangement|lease|fairvalue", role
            ):
                continue
            if role in {r.role for group in self.rows.values() for r in group}:
                continue
            if not any(_qname(node).split(":", 1)[-1] in accepted_tags for node in tree.all_nodes):
                continue
            raw_rows = xbrl.get_statement(role)
            rows = self._rows(raw_rows, role, tree)
            self.notes[role] = [
                r
                for r in rows
                if r.tag in accepted_tags
                or not instrument_classification
                and r.concept
                in {
                    face.concept
                    for face in self.rows["BalanceSheet"]
                    if "LeaseLiability" in face.concept
                }
            ]
            self._relationships(xbrl, role)

        concepts = {r.concept for rows in (*self.rows.values(), *self.notes.values()) for r in rows}
        concepts |= {"us-gaap:" + t for t in RESTRICTED_CASH_TAGS | {COMBINED_CASH}}
        pattern = "^(?:" + "|".join(re.escape(c) for c in sorted(concepts)) + ")$"
        for item in xbrl.facts.query().by_concept(pattern).execute():
            ctx = xbrl.contexts[item["context_ref"]]
            if str(ctx.entity.get("identifier", "")).lstrip("0") != str(cik).lstrip("0"):
                continue
            value = item.get("numeric_value")
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not isfinite(value)
            ):
                continue
            end = ctx.period.get("endDate") or ctx.period.get("instant")
            if not end or date.fromisoformat(end) > filing.period:
                continue
            start = ctx.period.get("startDate")
            unit_info = xbrl.units.get(item.get("unit_ref"), {})
            measure = unit_currency_measure(unit_info)
            if not measure or unit_info.get("denominator"):
                continue
            unit = measure.rsplit(":", 1)[-1]
            if not re.fullmatch(r"[A-Z]{3}", unit):
                continue
            key = (
                item["concept"],
                date.fromisoformat(start) if start else None,
                date.fromisoformat(end),
            )
            dims = tuple(sorted(ctx.dimensions.items()))
            ident = f"{item['concept']}@{item['context_ref']}:{unit}"
            self.raw[key].append((unit, dims, value, ident, item.get("decimals")))

    @staticmethod
    def _rows(rows, role, tree):
        return [
            Row(
                _qname(row["concept"]),
                _label(row["label"]),
                row.get("standard_concept", ""),
                role,
                index,
                row["values"],
                row.get("decimals", {}),
            )
            for index, row in enumerate(rows)
            if row.get("values")
            and not row.get("is_abstract")
            and (tree is None or row["concept"] in tree.all_nodes)
        ]

    def _relationships(self, xbrl, role):
        tree = getattr(xbrl, "calculation_trees", {}).get(role)
        if tree:
            for arc in tree.all_arcs:
                self.parents[role].setdefault(_qname(arc.child_id), {})[_qname(arc.parent_id)] = (
                    arc.weight
                )
        if hasattr(xbrl, "get_valid_dimensions_for_role"):
            self.axes[role] = {_qname(axis) for axis in xbrl.get_valid_dimensions_for_role(role)}
        if hasattr(xbrl, "axes_for_role") and hasattr(xbrl, "domains_for_role"):
            domains = xbrl.domains_for_role(role)
            for axis_id, axis in xbrl.axes_for_role(role).items():
                domain = domains.get(axis.domain_id)
                if domain and not axis.is_typed_dimension:
                    self.members[(role, _qname(axis_id))] = {
                        _qname(member) for member in domain.members
                    }
        presentation = getattr(xbrl, "presentation_trees", {}).get(role)
        if presentation:
            self.presentation_parents[role] = {
                _qname(node_id): _qname(node.parent) if node.parent else None
                for node_id, node in presentation.all_nodes.items()
            }

    def ancestors(self, row):
        visited = set()
        pending = list(self.parents[row.role].get(row.concept, {}))
        while pending:
            parent = pending.pop()
            if parent not in visited:
                visited.add(parent)
                pending.extend(self.parents[row.role].get(parent, {}))
        return visited

    def descendants(self, row):
        visited = set()
        pending = [row.concept]
        while pending:
            parent = pending.pop()
            for child, parents in self.parents[row.role].items():
                if parent in parents and child not in visited:
                    visited.add(child)
                    pending.append(child)
        return visited

    def positive_parent(self, row):
        return any(weight == 1 for weight in self.parents[row.role].get(row.concept, {}).values())

    def match(self, row, period):
        start, end = period
        key = f"duration_{start}_{end}" if start else f"instant_{end}"
        if key not in row.values:
            return None
        displayed = row.values[key]
        if not isinstance(displayed, (int, float)) or not isfinite(displayed):
            return None
        facts = self.raw[(row.concept, start, end)]
        direct = defaultdict(list)
        for unit, dims, value, ident, decimals in facts:
            if not dims:
                direct[unit].append((value, ident, decimals))
        if len(direct) == 1:
            unit, entries = next(iter(direct.items()))
            matching = [
                (value, ident, decimals) for value, ident, decimals in entries if value == displayed
            ]
            if matching:
                lower = max(rounding_interval(v, d)[0] for v, _, d in entries)
                upper = min(rounding_interval(v, d)[1] for v, _, d in entries)
                # Distinct rounded disclosures for a single context are allowed
                # only if the precise face value is consistent with all of them.
                if lower <= displayed <= upper:
                    value, ident, _ = sorted(matching, key=lambda entry: entry[1])[0]
                    return Amount(
                        value,
                        unit,
                        start,
                        end,
                        row.concept,
                        row.role,
                        (ident,),
                        (f"{ident}={value}",),
                    )
        if direct or start:
            return None
        axes = self.axes.get(row.role, {RELATED_PARTIES})
        groups = defaultdict(dict)
        for unit, dims, value, ident, _ in facts:
            if len(dims) == 1 and dims[0][0] in axes and isinstance(dims[0][1], str):
                axis, member = dims[0]
                groups[(unit, axis)].setdefault(member, {})[value] = ident
        candidates = []
        for (unit, axis), parts in groups.items():
            if len(parts) < 2 or any(len(v) != 1 for v in parts.values()):
                continue
            expected_members = self.members.get((row.role, axis))
            if axis == RELATED_PARTIES:
                expected_members = PARTY_MEMBERS
            if not expected_members or set(parts) != expected_members:
                continue
            amounts = []
            for values in parts.values():
                value, ident = next(iter(values.items()))
                amounts.append(
                    Amount(
                        value,
                        unit,
                        start,
                        end,
                        row.concept,
                        row.role,
                        (ident,),
                        (f"{ident}={value}",),
                    )
                )
            total = _combine(amounts, row.concept, row.role)
            if total and total.value == displayed:
                explanation = (
                    "filed related + nonrelated parties"
                    if axis == RELATED_PARTIES
                    else f"face dimension {axis}"
                )
                candidates.append(
                    Amount(
                        total.value,
                        total.unit,
                        start,
                        end,
                        row.concept,
                        row.role,
                        total.contexts,
                        (explanation, *total.terms),
                    )
                )
        if len(candidates) == 1:
            return candidates[0]
        return None

    def periods(self, name):
        return sorted(
            {
                p
                for row in self.rows[name]
                for key in row.values
                if (p := _period(key)) and p[1] <= self.filing.period
            },
            key=lambda p: (p[1], p[0] or date.min),
        )

    def unique(self, rows, period):
        matches = [self.match(row, period) for row in rows]
        matches = [a for a in matches if a]
        if len({(a.value, a.unit) for a in matches}) == 1:
            return matches[0]
        return None

    def disclosed(self, row, period, dimensions):
        """Match an explicitly scoped note fact, without summing dimension members."""
        values = [entry for entry in self.raw[(row.concept, *period)] if dimensions(entry[1])]
        key = f"duration_{period[0]}_{period[1]}" if period[0] else f"instant_{period[1]}"
        displayed = row.values.get(key)
        if len({(unit, dims) for unit, dims, *_ in values}) != 1:
            return None
        matches = [
            (unit, ident, decimals)
            for unit, _, value, ident, decimals in values
            if value == displayed
        ]
        if not matches or not all(
            rounding_interval(value, decimals)[0]
            <= displayed
            <= rounding_interval(value, decimals)[1]
            for _, _, value, _, decimals in values
        ):
            return None
        unit, ident, _ = min(matches, key=lambda item: item[1])
        return Amount(
            displayed,
            unit,
            *period,
            row.concept,
            row.role,
            (ident,),
            (f"{ident}={displayed}",),
        )

    def agrees(self, total, components, weights=None):
        if not total or any(not amount for amount in components):
            return False
        weights = weights or (1,) * len(components)
        return all(
            (part.unit, part.start, part.end) == (total.unit, total.start, total.end)
            for part in components
        ) and abs(
            total.value - sum(part.value * w for part, w in zip(components, weights, strict=True))
        ) <= self.rounding_error(total) + sum(
            abs(w) * self.rounding_error(part) for part, w in zip(components, weights, strict=True)
        )

    def corroborate(self, total, components, weights, description):
        """Keep the more direct filed amount and retain its independently bound rollup."""
        if not self.agrees(total, components, weights):
            return None
        proof = _combine(components, description, total.role, weights=weights)
        if not proof or set(total.contexts) & set(proof.contexts):
            return None
        return replace(
            total,
            terms=(*total.terms, f"checked {description}: " + ", ".join(proof.terms)),
            strategy="accounting_identity",
        )

    def _top_rows(self, rows):
        concepts = {r.concept for r in rows}
        return [r for r in rows if not (self.ancestors(r) & (concepts - {r.concept}))]

    def revenue(self, period):
        rows = []
        for row in self.rows["IncomeStatement"]:
            if (
                (row.tag in REVENUE_TAGS or row.standard == "Revenue")
                and REVENUE_LABEL.fullmatch(row.label)
                and self.match(row, period)
            ):
                rows.append(row)
        rows = self._top_rows(rows)
        total = self.unique(rows, period)
        if total:
            scope = (
                "net interest revenue"
                if total.concept.endswith("RevenuesNetOfInterestExpense")
                or any(
                    r.concept == total.concept and "net of interest expense" in r.label.lower()
                    for r in rows
                )
                else "total revenue"
            )
            return Amount(
                total.value,
                total.unit,
                total.start,
                total.end,
                total.concept,
                total.role,
                total.contexts,
                total.terms,
                scope,
            )
        return None

    def rounding_error(self, amount):
        """Maximum filing rounding error of a single matched fact."""
        if len(amount.contexts) != 1:
            return 0
        widths = [
            rounding_interval(value, decimals)[1] - value
            for unit, dims, value, ident, decimals in self.raw[
                (amount.concept, amount.start, amount.end)
            ]
            if not dims
            and unit == amount.unit
            and ident == amount.contexts[0]
            and value == amount.value
        ]
        return min(widths, default=0)

    def operating_income(self, period):
        rows = self.rows["IncomeStatement"]
        revenue = self.revenue(period)
        # Banking and insurance interest have a different operating meaning.
        if not revenue or revenue.scope != "total revenue":
            return None
        if any(
            r.tag
            in {
                "InterestAndDividendIncomeOperating",
                "InterestIncomeOperating",
                "InsuranceServicesRevenue",
                "PremiumsEarnedNet",
                "ProvisionForLoanLeaseAndOtherLosses",
            }
            and self.match(r, period)
            for r in rows
        ):
            return None
        pretax_rows = [r for r in rows if r.tag in PRETAX_TAGS and self.match(r, period)]
        if len(pretax_rows) != 1:
            return None
        pretax = pretax_rows[0]
        root = self.match(pretax, period)
        by_concept = defaultdict(list)
        for row in rows:
            if row.index < pretax.index and self.match(row, period):
                by_concept[row.concept].append(row)
        if revenue.concept not in self.descendants(pretax):
            return None
        start_index = min(r.index for r in by_concept[revenue.concept])
        if any(
            row.index >= start_index and row.concept not in self.descendants(pretax)
            for group in by_concept.values()
            for row in group
        ):
            return None

        def classify(row, amount, seen):
            if row.concept in seen:
                return None
            if row.concept.startswith("us-gaap:") and row.tag in NONOPERATING_TAGS:
                return [(amount, 1, False)]
            if row.concept.startswith("us-gaap:") and row.tag in OPERATING_TAGS:
                return [(amount, 1, True)]
            return expand(row, amount, seen)

        def expand(row, amount, seen):
            inputs, leaves = [], []
            for concept, parents in self.parents[row.role].items():
                if row.concept not in parents:
                    continue
                # A calculation network can list mutually exclusive lines
                # from other displayed periods. A current row must match.
                key = f"duration_{period[0]}_{period[1]}"
                if not any(r.concept == concept and key in r.values for r in rows):
                    if self.raw.get((concept, *period)):
                        return None
                    continue
                candidates = by_concept[concept]
                if len(candidates) != 1 or parents[row.concept] not in {1, -1}:
                    return None
                child = candidates[0]
                child_amount = self.match(child, period)
                if child_amount.unit != amount.unit:
                    return None
                weight = parents[row.concept]
                parts = classify(child, child_amount, seen | {row.concept})
                if not parts:
                    return None
                inputs.append((child_amount, weight))
                leaves.extend((leaf, sign * weight, operating) for leaf, sign, operating in parts)
            error = sum(self.rounding_error(child) for child, _ in inputs) + self.rounding_error(
                amount
            )
            if (
                inputs
                and abs(sum(child.value * weight for child, weight in inputs) - amount.value)
                <= error
            ):
                return leaves
            return None

        leaves = expand(pretax, root, set())
        if not leaves or not any(operating for _, _, operating in leaves):
            return None
        nonoperating = [(amount, -weight) for amount, weight, operating in leaves if not operating]
        if not nonoperating or len(
            {ctx for amount, _, _ in leaves for ctx in amount.contexts}
        ) != sum(len(amount.contexts) for amount, _, _ in leaves):
            return None
        return _combine(
            [root, *(amount for amount, _ in nonoperating)],
            "filed pretax income less signed non-operating contributions",
            root.role,
            scope="operating",
            weights=(1, *(weight for _, weight in nonoperating)),
        )

    def gross(self, period):
        rows = self.rows["IncomeStatement"]
        direct_rows = [r for r in rows if r.tag == "GrossProfit"]
        if direct_rows:
            return self.unique(direct_rows, period)
        revenue = self.revenue(period)
        if not revenue:
            return None
        costs = [
            r
            for r in rows
            if r.tag in {"CostOfRevenue", "CostOfGoodsAndServicesSold", "CostOfGoodsSold"}
            and re.fullmatch(
                r"(?i)(?:total )?costs? of (?:revenues?|sales|goods (?:and services )?sold|products sold)",
                r.label,
            )
        ]
        # Exclusively accept a clearly complete cost caption and the same
        # filing's calculation network, not a component of multiple costs.
        candidates = [
            r
            for r in costs
            if self.positive_parent(r)
            or any(w == -1 for w in self.parents[r.role].get(r.concept, {}).values())
        ]
        active_costs = [
            r
            for r in rows
            if re.search(r"(?i)^costs? of (?:revenues?|sales|goods|services|products)", r.label)
            and self.match(r, period)
        ]
        if len(self._top_rows(active_costs)) > 1:
            return None
        cost = self.unique(candidates, period)
        if cost and cost.value >= 0 and revenue.value >= 0:
            return _combine(
                [revenue, cost], "revenue less total cost of revenue", revenue.role, weights=(1, -1)
            )
        return None

    def cash(self, period):
        rows = self.rows["BalanceSheet"]
        direct = self.unique(
            [r for r in rows if r.tag in CASH_TAGS and CASH_LABEL.fullmatch(r.label)], period
        )
        if direct:
            return direct
        if any(r.tag in {"CashAndDueFromBanks", "InterestBearingDepositsInBanks"} for r in rows):
            return None
        combined = self.unique([r for r in rows if r.tag == COMBINED_CASH], period)
        # The balance sheet alone cannot turn a restricted-cash-inclusive tag
        # into unrestricted cash. Use an explicitly filed cash reconciliation.
        if not combined:
            combined = self.unique(
                [r for r in self.rows["CashFlowStatement"] if r.tag == COMBINED_CASH], period
            )
        if combined:
            direct = self.unique(
                [
                    r
                    for r in self.rows["CashFlowStatement"]
                    if r.tag in CASH_TAGS and "restricted cash" not in r.label.lower()
                ],
                period,
            )
            if direct and direct.unit == combined.unit and 0 <= direct.value <= combined.value:
                return direct
            restricted = self.raw[("us-gaap:RestrictedCashAndCashEquivalents", *period)]
            exact = {(unit, value): ident for unit, dims, value, ident, _ in restricted if not dims}
            if len(exact) == 1:
                (unit, value), ident = next(iter(exact.items()))
                if unit == combined.unit and 0 <= value <= combined.value:
                    part = Amount(
                        value,
                        unit,
                        *period,
                        "us-gaap:RestrictedCashAndCashEquivalents",
                        combined.role,
                        (ident,),
                        (f"{ident}={value}",),
                    )
                    return _combine(
                        [combined, part], "cash reconciliation", combined.role, weights=(1, -1)
                    )
        return None

    def backfill_cash(self, period):
        rows = self.rows["BalanceSheet"]
        if any(
            row.concept in {"us-gaap:CashAndDueFromBanks", "us-gaap:InterestBearingDepositsInBanks"}
            for row in rows
        ):
            return None
        # The exact unrestricted standard concept can include a caption
        # explaining that part of the consolidated balance is held by a VIE.
        candidates = [
            row
            for row in rows
            if row.concept in {"us-gaap:" + tag for tag in CASH_TAGS}
            and CASH_LABEL.fullmatch(
                re.sub(
                    r"(?i)\s*\(includes [^()]* relating to variable interest entities\)$",
                    "",
                    row.label,
                )
            )
            and self.positive_parent(row)
        ]
        if amount := self.unique(candidates, period):
            return replace(amount, strategy="direct") if amount.value >= 0 else None
        # Some issuers use the broader tag on both faces. Require an explicit
        # cash-only face and closing cash flow caption and no contradictory
        # restricted-cash disclosure in the accession.
        if any(
            value != 0
            for tag in RESTRICTED_CASH_TAGS
            for _unit, _dims, value, _ref, _decimals in self.raw[("us-gaap:" + tag, *period)]
        ):
            return None
        rows = [r for r in rows if r.concept == "us-gaap:" + COMBINED_CASH]
        face = self.unique(
            [r for r in rows if CASH_LABEL.fullmatch(r.label) and self.positive_parent(r)], period
        )
        closing_rows = [
            r
            for r in self.rows["CashFlowStatement"]
            if r.concept == "us-gaap:" + COMBINED_CASH
            and re.fullmatch(
                r"(?i)cash and cash equivalents,? (?:at (?:the )?)?end of (?:the )?(?:period|year)",
                r.label,
            )
        ]
        closing = self.unique(closing_rows, period)
        if face and closing and face.value >= 0 and self.agrees(face, [closing]):
            return replace(
                face,
                strategy="alias",
                terms=(
                    *face.terms,
                    f"cash-only balance sheet and cash flow captions ({closing.role})",
                ),
            )
        return None

    def backfill_income(self, metric, period):
        rows = self.rows["IncomeStatement"]
        if metric == "da":
            # A pure, consolidated cash flow line can be an extension or
            # omit an arc. A mixed or narrower addback cannot establish D&A.
            flow_rows = self.rows["CashFlowStatement"]
            candidates = [
                r
                for r in flow_rows
                if DA_LABEL.fullmatch(r.label)
                and (
                    r.concept in {"us-gaap:" + tag for tag in DA_TAGS}
                    or not r.concept.startswith("us-gaap:")
                    and self.positive_parent(r)
                )
                and self.match(r, period)
            ]
            root = self.unique(self._top_rows(candidates), period)
            if (
                root
                and root.value >= 0
                and not any(
                    r.concept != root.concept
                    and re.search(r"(?i)amortiz|depreciat|deplet", r.label)
                    and self.match(r, period)
                    and root.concept not in self.ancestors(r)
                    for r in flow_rows
                )
            ):
                return replace(
                    root,
                    scope="total D&A",
                    strategy="alias" if root.concept.startswith("us-gaap:") else "custom_tag",
                )
            if not any(
                re.search(r"(?i)amortiz|depreciat|deplet|accretion", r.label)
                and self.match(r, period)
                for r in flow_rows
            ):
                face = [
                    r
                    for r in rows
                    if r.concept
                    in {
                        "us-gaap:DepreciationDepletionAndAmortization",
                        "us-gaap:DepreciationAndAmortization",
                    }
                    and DA_LABEL.fullmatch(r.label)
                    and any(
                        name in self.ancestors(r)
                        for name in (
                            "us-gaap:CostsAndExpenses",
                            "us-gaap:OperatingExpenses",
                            "us-gaap:OperatingIncomeLoss",
                        )
                    )
                ]
                amount = self.unique(face, period)
                if (
                    amount
                    and amount.value >= 0
                    and not any(
                        r.concept != amount.concept
                        and re.search(r"(?i)amortiz|depreciat|deplet|accretion", r.label)
                        and self.match(r, period)
                        and amount.concept not in self.ancestors(r)
                        for r in rows
                    )
                ):
                    return replace(amount, scope="total D&A", strategy="direct")
            return None
        if metric == "gross":
            target = "us-gaap:GrossProfit"
            captions = r"(?i)(?:total )?gross (?:profit|loss|margin)(?: \(loss\))?"
            costs = {
                "us-gaap:CostOfRevenue",
                "us-gaap:CostOfGoodsAndServicesSold",
                "us-gaap:CostOfGoodsSold",
                "us-gaap:CostOfServices",
            }
        else:
            target = "us-gaap:OperatingIncomeLoss"
            captions = r"(?i)(?:total )?(?:income|profit|loss) from operations|operating (?:income|profit|loss)(?: \(loss\))?"
            costs = {
                "us-gaap:OperatingExpenses",
                "us-gaap:CostsAndExpenses",
                "us-gaap:OperatingCostsAndExpenses",
                "us-gaap:CostOfRevenue",
                "us-gaap:SellingGeneralAndAdministrativeExpense",
            }
        revenue = self.revenue(period)
        if not revenue or revenue.scope != "total revenue":
            return None
        custom = [
            r
            for r in rows
            if not r.concept.startswith("us-gaap:") and re.fullmatch(captions, r.label)
        ]
        proposals = []
        for concept in {target, *(r.concept for r in custom)}:
            children = {
                child: parents[concept]
                for child, parents in self.parents[revenue.role].items()
                if concept in parents
            }
            if children.get(revenue.concept) != 1 or len(children) < 2:
                continue
            inputs = [revenue]
            for child, weight in children.items():
                if child == revenue.concept:
                    continue
                cost_rows = [
                    r
                    for r in rows
                    if r.concept == child
                    and not re.search(r"(?i)exclud|exclusive|before depreciation|net of", r.label)
                ]
                cost = self.unique(cost_rows, period)
                if child not in costs or weight != -1 or not cost or cost.value < 0:
                    break
                inputs.append(cost)
            else:
                if len({a.concept for a in inputs}) != len(inputs) or any(
                    {a.concept for a in inputs if a.concept != r.concept} & self.ancestors(r)
                    for r in rows
                    if r.concept in children
                ):
                    continue
                weights = (1, *(-1 for _ in inputs[1:]))
                subtotal_rows = [r for r in rows if r.concept == concept]
                filed = self.unique(subtotal_rows, period)
                if filed:
                    amount = self.corroborate(filed, inputs, weights, "filing calculation subtotal")
                    if amount and concept != target:
                        amount = replace(amount, strategy="custom_tag")
                elif any(self.raw[(concept, *period)]) or concept != target:
                    amount = None
                else:
                    amount = _combine(
                        inputs, target + " calculation", revenue.role, weights=weights
                    )
                    if amount:
                        amount = replace(amount, strategy="linkbase")
                if amount:
                    proposals.append(
                        replace(amount, scope="operating" if metric == "operating" else "gross")
                    )
        if len({(a.value, a.unit) for a in proposals}) == 1:
            return min(proposals, key=lambda a: (a.strategy == "linkbase", a.concept))
        return None

    def backfill_debt(self, period, existing):
        out = {}
        rows = self.rows["BalanceSheet"]
        note_rows = [r for group in self.notes.values() for r in group]

        def paper_scope(dims):
            return (
                bool(dims)
                and {axis for axis, _ in dims} <= PAPER_AXES
                and (
                    "us-gaap:CommercialPaperMember" in {member for _, member in dims}
                    or {axis for axis, _ in dims} == {"us-gaap:DebtInstrumentAxis"}
                )
                and all(
                    member == "us-gaap:CarryingReportedAmountFairValueDisclosureMember"
                    for axis, member in dims
                    if axis == "us-gaap:FairValueByMeasurementBasisAxis"
                )
            )

        def unique_candidates(amounts):
            usable = [a for a in amounts if a and a.value >= 0]
            if len({(a.unit, a.value) for a in usable}) == 1:
                return usable[0]
            return None

        paper_rows = [
            r
            for r in (*rows, *note_rows)
            if r.concept == "us-gaap:CommercialPaper"
            and (
                re.fullmatch(
                    r"(?i)(?:(?:commercial paper program|carrying amount)\s*[-–]\s*)?commercial paper(?: outstanding)?",
                    r.label,
                )
                or r.label.casefold() == "commercial paper program"
                and self.parents[r.role].get(r.concept, {}).get("us-gaap:ShortTermBorrowings") == 1
            )
        ]
        paper = unique_candidates([self.match(r, period) for r in paper_rows])
        if paper:
            out["commercial_paper"] = replace(paper, strategy="direct")
        elif not any(not dims for _, dims, *_ in self.raw[("us-gaap:CommercialPaper", *period)]):
            # The tag establishes the instrument. An explicit scope is usable
            # only where the filing shows one consistent program/aggregate.
            dims = {
                dims
                for _, dims, *_ in self.raw[("us-gaap:CommercialPaper", *period)]
                if paper_scope(dims)
            }
            if len(dims) == 1:
                paper = unique_candidates(
                    [self.disclosed(r, period, paper_scope) for r in paper_rows]
                )
                if paper:
                    out["commercial_paper"] = replace(paper, strategy="note_dimension")

        if "short_debt" not in existing:
            shorts = [
                r
                for r in note_rows
                if r.concept == "us-gaap:ShortTermBorrowings"
                and re.fullmatch(r"(?i)(?:total )?short[- ]term (?:debt|borrowings?)", r.label)
            ]
            if short := unique_candidates([self.match(r, period) for r in shorts]):
                out["short_debt"] = replace(short, strategy="direct")
            elif short := self.short_borrowings_rollup(period):
                out["short_debt"] = short
        if "debt" in existing:
            return out
        total_tags = {
            "us-gaap:LongTermDebt",
            "us-gaap:LongTermDebtAndCapitalLeaseObligationsIncludingCurrentMaturities",
        }
        direct = self.unique(
            [
                r
                for r in rows
                if r.concept in total_tags
                and r.tag.endswith("IncludingCurrentMaturities")
                and TERM_TOTAL_CAPTION.fullmatch(r.label.split(" (includes ", 1)[0])
                and "us-gaap:Liabilities" in self.ancestors(r)
            ],
            period,
        )
        if direct and direct.value >= 0:
            out["debt"] = replace(direct, strategy="direct")
            return out

        if carrying_total := existing.get("total_debt"):
            checked = []
            carrying_scope = (
                (
                    "us-gaap:FairValueByMeasurementBasisAxis",
                    "us-gaap:CarryingReportedAmountFairValueDisclosureMember",
                ),
            )
            for notes in self.notes.values():
                if not any(
                    row.concept == "us-gaap:LongTermDebt"
                    and re.fullmatch(
                        r"(?i)long[- ]term debt,? including current portion", row.label
                    )
                    for row in notes
                ):
                    continue
                for row in notes:
                    if (
                        row.concept != "us-gaap:LongTermDebt"
                        or row.label.casefold() != "carrying amount"
                    ):
                        continue
                    reported = self.disclosed(row, period, lambda dims: dims == carrying_scope)
                    if reported and reported.value >= 0 and reported.value == carrying_total.value:
                        checked.append(
                            self.corroborate(reported, [carrying_total], (1,), "face carrying debt")
                        )
            if term := unique_candidates(checked):
                out["debt"] = term
                return out

        face = self.unique(
            [
                r
                for r in rows
                if r.concept == "us-gaap:LongTermDebtNoncurrent"
                and "us-gaap:Liabilities" in self.ancestors(r)
            ],
            period,
        )
        if not face or face.value < 0:
            return out
        totals = []
        for role, notes in self.notes.items():
            if not re.search(r"(?i)debt|borrow", role):
                continue
            current = self.unique(
                [r for r in notes if r.concept == "us-gaap:LongTermDebtCurrent"], period
            )
            noncurrent = self.unique([r for r in notes if r.concept == face.concept], period)
            if not self.agrees(face, [noncurrent]):
                continue
            if not current:
                totals.append(self.notes_payable_carrying_value(notes, period, face))
                continue
            if current.value < 0:
                continue
            parts = [current, face]
            term = self.unique(
                [
                    r
                    for r in notes
                    if r.concept in total_tags and TERM_TOTAL_CAPTION.fullmatch(r.label)
                ],
                period,
            )
            if term and term.value >= 0:
                totals.append(
                    self.corroborate(term, parts, (1, 1), "current + face noncurrent term debt")
                )
                continue
            # Gross scheduled debt may include debt issue costs. Adjust only
            # with one explicitly signed expense and a tie to both portions.
            gross = self.unique(
                [
                    r
                    for r in notes
                    if r.concept == "us-gaap:DebtInstrumentCarryingAmount"
                    and re.fullmatch(r"(?i)long[- ]term debt,? gross", r.label)
                ],
                period,
            )
            expense = self.unique(
                [
                    r
                    for r in notes
                    if r.concept == "us-gaap:UnamortizedDebtIssuanceExpense"
                    or r.concept == "us-gaap:DeferredFinanceCostsNet"
                    and re.fullmatch(
                        r"(?i)less unamortized debt discounts and issuance costs", r.label
                    )
                ],
                period,
            )
            term = _combine(parts, "current + face noncurrent term debt", role)
            if gross and gross.value >= 0 and expense and expense.value >= 0 and term:
                totals.append(
                    self.corroborate(
                        term, [gross, expense], (1, -1), "gross term debt less issue costs"
                    )
                )
        if term := unique_candidates(totals):
            out["debt"] = term
        return out

    def notes_payable_carrying_value(self, rows, period, face):
        """Validate the term-maturity meaning of DebtCurrent within a debt schedule."""
        captions = {
            "us-gaap:NotesPayable": r"notes payable",
            "us-gaap:DebtCurrent": r"less:\s*current portion(?: of long[- ]term debt)?",
            "us-gaap:DebtInstrumentUnamortizedDiscountPremiumAndDebtIssuanceCostsNet": (
                r"less:\s*unamortized discounts? and debt issuance costs"
            ),
            "us-gaap:LongTermDebtNoncurrent": r"total long[- ]term debt",
        }
        schedule = []
        for concept, caption in captions.items():
            item = [
                row
                for row in rows
                if row.concept == concept and re.fullmatch(caption, row.label, re.I)
            ]
            if len(item) != 1 or not (amount := self.match(item[0], period)) or amount.value < 0:
                return None
            schedule.append((item[0].index, amount))
        indexes, (principal, current, discount, noncurrent) = zip(*schedule, strict=True)
        if indexes != tuple(sorted(set(indexes))) or not self.agrees(face, [noncurrent]):
            return None
        term = _combine([face, current], "current + face noncurrent term debt", noncurrent.role)
        return (
            self.corroborate(
                term, [principal, discount], (1, -1), "notes payable less issuance costs"
            )
            if term
            else None
        )

    def short_borrowings_rollup(self, period):
        current_debt = "us-gaap:DebtCurrent"
        term = "us-gaap:LongTermDebtCurrent"
        allowed = {
            "us-gaap:ShortTermBorrowings",
            "us-gaap:OtherShortTermBorrowings",
            "us-gaap:CommercialPaper",
        }
        face = self.unique(
            [
                r
                for r in self.rows["BalanceSheet"]
                if r.concept == current_debt and self.positive_parent(r)
            ],
            period,
        )
        if not face:
            return None
        candidates = []
        for role, notes in self.notes.items():
            visible = {r.concept for r in notes if f"instant_{period[1]}" in r.values}
            children = {
                child: parents[current_debt]
                for child, parents in self.parents[role].items()
                if current_debt in parents and (child in visible or self.raw[(child, *period)])
            }
            if (
                term not in children
                or len(children) < 2
                or set(children) - allowed - {term}
                or set(children.values()) != {1}
                or any(
                    self.ancestors(r) & (children.keys() - {r.concept})
                    for r in notes
                    if r.concept in children
                )
            ):
                continue
            amounts = {
                tag: self.unique([row for row in notes if row.concept == tag], period)
                for tag in sorted(children)
            }
            if any(a is None or a.value < 0 for a in amounts.values()) or not self.agrees(
                face, list(amounts.values())
            ):
                continue
            maturity = amounts.pop(term)
            if face.value < maturity.value or face.contexts == maturity.contexts:
                continue
            short = _combine(
                [face, maturity], "current debt less current term maturities", role, weights=(1, -1)
            )
            if short:
                matched = self.corroborate(
                    short,
                    list(amounts.values()),
                    tuple(1 for _ in amounts),
                    "non-overlapping short borrowings in the same note",
                )
                if matched:
                    candidates.append(matched)
        if len({(a.unit, a.value) for a in candidates}) == 1:
            return candidates[0]
        return None

    def da(self, period):
        rows = []
        for row in self.rows["CashFlowStatement"]:
            # Broad tags including impairment, accretion, or other items are
            # candidates only when an independent pure D&A amount corroborates them.
            if (
                (row.tag in DA_TAGS or row.tag == "DepreciationAmortizationAndAccretionNet")
                and DA_LABEL.fullmatch(row.label)
                and self.positive_parent(row)
            ) and self.match(row, period):
                rows.append(row)
        total = self.unique(self._top_rows(rows), period)
        if not total:
            # A separately reported depreciation and intangible amortization
            # pair is a complete D&A reconciliation when both are CF addbacks.
            dep = [
                r
                for r in self.rows["CashFlowStatement"]
                if r.tag in {"Depreciation", "DepreciationAmortizationAndAccretionNet"}
                and re.fullmatch(
                    r"(?i)depreciation(?: and amortization)?(?: of property(?:, plant)? and equipment)?",
                    r.label,
                )
                and self.positive_parent(r)
            ]
            amort = [
                r
                for r in self.rows["CashFlowStatement"]
                if r.tag == "AmortizationOfIntangibleAssets" and self.positive_parent(r)
            ]
            parts = [self.unique(dep, period), self.unique(amort, period)]
            if all(parts) and parts[0].role == parts[1].role:
                total = _combine(parts, "depreciation + intangible amortization", parts[0].role)
        if not total:
            # Income and cash flow statement corroboration of the same amount
            # (e.g. REITs with different concept tags) is sufficient.
            income = self.unique(
                [
                    r
                    for r in self.rows["IncomeStatement"]
                    if r.tag in DA_TAGS and DA_LABEL.fullmatch(r.label)
                ],
                period,
            )
            broad = self.unique(
                [
                    r
                    for r in self.rows["CashFlowStatement"]
                    if r.tag == "DepreciationAmortizationAndAccretionNet"
                    and DA_LABEL.fullmatch(r.label)
                ],
                period,
            )
            if income and broad and income.value == broad.value and income.unit == broad.unit:
                total = income
        if not total:
            income_rows = self.rows["IncomeStatement"]
            if any(
                re.search(
                    r"(?i)(?:exclusive of|excluding) depreciation and amortization.*separately",
                    r.label,
                )
                for r in income_rows
            ):
                total = self.unique(
                    [r for r in income_rows if r.tag in DA_TAGS and DA_LABEL.fullmatch(r.label)],
                    period,
                )
        if total:
            return Amount(
                total.value,
                total.unit,
                total.start,
                total.end,
                total.concept,
                total.role,
                total.contexts,
                total.terms,
                "total D&A",
            )
        return None

    def debt(self, period):
        rows = self.rows["BalanceSheet"]
        groups = defaultdict(list)
        uncertain = False
        current_end = next((r.index for r in rows if r.tag == "LiabilitiesCurrent"), None)
        for r in rows:
            if not (r.tag in DEBT_TAGS or DEBT_LABEL.search(r.label)):
                continue
            ancestors = self.ancestors(r)
            # Retain only liability-side facts; avoid receivables, financing
            # ROU assets, equity reserves and operating leases.
            if not self.positive_parent(r):
                parent = self.presentation_parents.get(r.role, {}).get(r.concept)
                if parent and ("Liabilit" in parent or "Debt" in parent) and r.tag in DEBT_TAGS:
                    uncertain = True
                continue
            if not any("Liabilit" in p or "Debt" in p or "Borrow" in p for p in ancestors):
                continue
            if (
                "Asset" in r.concept
                or "Reserve" in r.concept
                or "OperatingLease" in r.concept
                or re.search(
                    r"(?i)securities borrowed|securities loaned|operating lease|esop debt retirement",
                    r.label,
                )
            ):
                continue
            period_key = f"instant_{period[1]}"
            if period_key not in r.values:
                # A row explicitly appearing only at a comparative date
                # cannot be imputed as zero in the current period.
                uncertain = True
                continue
            amount = self.match(r, period)
            if not amount:
                uncertain = True
                continue
            caption = r.label.lower()
            if r.tag in TOTAL_DEBT:
                kind = "total"
            elif (
                r.tag in NONCURRENT_DEBT
                or r.tag.lower().endswith("noncurrent")
                or re.search(r"(?i)net of current|less current|noncurrent", caption)
            ):
                kind = "noncurrent"
            elif r.tag == "DebtCurrent":
                kind = "current"
            elif (
                r.tag in SHORT_DEBT
                or r.tag == "LinesOfCreditCurrent"
                or re.search(
                    r"(?i)short.term|commercial paper|notes payable|loans and notes payable",
                    caption,
                )
            ):
                kind = "short" if "lease" not in caption else "current"
            elif (
                r.tag in CURRENT_DEBT
                or r.tag.lower().endswith("current")
                or re.search(r"(?i)current portion|current maturit|within one year", caption)
            ):
                kind = "current"
            elif r.tag in AMBIGUOUS_DEBT or re.search(r"(?i)long.term", caption):
                kind = "noncurrent" if current_end is not None else "other"
            elif r.tag in {"SecuredDebt", "UnsecuredDebt", "UnsecuredLongTermDebt", "LineOfCredit"}:
                kind = "other"
            else:
                uncertain = True
                continue
            if kind == "noncurrent" and (
                "us-gaap:LiabilitiesCurrent" in ancestors
                or current_end is not None
                and r.index < current_end
            ):
                kind = "current"
            groups[kind].append((r, amount))

        all_items = [pair for items in groups.values() for pair in items]
        # Eliminate children only when the actual calculation arc establishes
        # inclusion in another selected debt subtotal. A shared liability
        # parent alone establishes separate face lines, not inclusion.
        selected = {r.concept for r, _ in all_items}
        root_items = [
            (r, a) for r, a in all_items if not (self.ancestors(r) & (selected - {r.concept}))
        ]
        if len({r.concept for r, _ in root_items}) != len(root_items):
            uncertain = True
        total_direct = [(r, a) for r, a in root_items if r.tag in TOTAL_DEBT]
        if total_direct and len(root_items) != 1:
            # Standalone total and standalone components can overlap.
            uncertain = True
        covered = set()
        for row, _ in root_items:
            children = self.descendants(row)
            if children & covered:
                uncertain = True
            covered.update(children)

        def group_amounts(kind, *, term_only=False):
            pairs = groups[kind]
            rows = self._top_rows([row for row, _ in pairs])
            return [
                amount
                for row, amount in pairs
                if row in rows
                and (
                    not term_only
                    or row.concept != "us-gaap:DebtCurrent"
                    and row.tag
                    not in {
                        "FinanceLeaseLiabilityCurrent",
                        "FinanceLeaseLiabilityNoncurrent",
                        "LinesOfCreditCurrent",
                        "LinesOfCreditNoncurrent",
                    }
                )
            ]

        out = {}
        short = group_amounts("short")
        current = group_amounts("current", term_only=True)
        noncurrent = group_amounts("noncurrent", term_only=True)
        if short:
            out["short_debt"] = _combine(short, "short-term borrowings", short[0].role)
        note_debt = self.note_debt(period, noncurrent) if not current and noncurrent else {}
        if note_debt.get("debt"):
            out["debt"] = note_debt["debt"]
        if not short and note_debt.get("short_debt"):
            out["short_debt"] = note_debt["short_debt"]
        if not current and not noncurrent:
            direct_longterm = self.unique(
                [
                    r
                    for r, _ in groups["other"]
                    if r.tag
                    in {
                        "LongTermDebt",
                        "LongTermDebtAndCapitalLeaseObligationsIncludingCurrentMaturities",
                    }
                    and r.label.lower().startswith("long-term debt")
                ],
                period,
            )
            if direct_longterm:
                out["debt"] = direct_longterm
        if (
            current
            and noncurrent
            and not any(
                "short-term" in r.label.lower()
                for r, _ in groups["current"]
                if r.tag != "FinanceLeaseLiabilityCurrent"
            )
        ):
            out["debt"] = _combine(
                current + noncurrent, "current + noncurrent debt", current[0].role
            )
        if (
            not uncertain
            and root_items
            and (
                total_direct
                or groups["noncurrent"]
                and (groups["current"] or groups["short"])
                or groups["other"]
                and len(root_items) > 1
            )
        ):
            amounts = [a for _, a in root_items]
            combined_lease = any(
                "DebtAndFinanceLease" in r.tag or "DebtAndCapitalLease" in r.tag
                for r, _ in root_items
            )
            if not combined_lease and (finance := self.note_finance_lease(period)):
                # The lease note explicitly locates finance leases outside
                # debt on the balance sheet. Replace any separately included
                # face lease components with their reconciled total.
                amounts = [
                    a
                    for r, a in root_items
                    if r.tag
                    not in {
                        "FinanceLeaseLiabilityCurrent",
                        "FinanceLeaseLiabilityNoncurrent",
                    }
                ] + [finance]
            out["total_debt"] = (
                amounts[0]
                if len(amounts) == 1
                else _combine(
                    amounts, "non-overlapping filed debt and finance lease lines", amounts[0].role
                )
            )
        if not uncertain and "total_debt" not in out and note_debt.get("debt"):
            debt = note_debt["debt"]
            other_short = out.get("short_debt")
            if other_short is not None or note_debt.get("all_debt"):
                amounts = [debt] + ([other_short] if other_short else [])
                if (finance := self.note_finance_lease(period)) and not any(
                    "FinanceLease" in term or "CapitalLease" in term for term in debt.terms
                ):
                    amounts.append(finance)
                out["total_debt"] = _combine(
                    amounts, "verified note carrying debt + separate borrowings/leases", debt.role
                )
        if "total_debt" not in out:
            # An extension is only a candidate here. The note must establish
            # the amount and scope before it can be added to the total.
            unknown = [
                (r, self.match(r, period))
                for r in rows
                if r.concept not in selected
                and self.positive_parent(r)
                and "us-gaap:Liabilities" in self.ancestors(r)
                and re.fullmatch(r"(?i)(?:senior )?(?:un)?secured (?:debt|notes)", r.label)
            ]
            if supplemental := self.reconciled_debt(period, root_items + unknown):
                out["total_debt"] = supplemental
        return {k: v for k, v in out.items() if v}

    def reconciled_debt(self, period, face_items):
        """Fallback for exact-scope face / carrying-value note reconciliations."""
        if not face_items or any(a is None or a.value < 0 for _, a in face_items):
            return None
        face_rows = self.rows["BalanceSheet"]
        if any(
            re.search(r"(?i)repurchase agreements|securit(?:y|ies) lending", row.label)
            and (amount := self.match(row, period))
            and amount.value
            for row in face_rows
            if self.positive_parent(row)
        ):
            return None
        if len({r.concept for r, _ in face_items}) != len(face_items):
            return None
        for row, _ in face_items:
            if any(
                other.concept != row.concept and other.concept in self.descendants(row)
                for other, _ in face_items
            ):
                return None
            if "lease" in row.label.lower():
                return None
        covered = {r.concept for r, _ in face_items}.union(
            *(self.descendants(r) for r, _ in face_items)
        )
        current_key = f"instant_{period[1]}"
        if any(
            r.concept not in covered
            and r.tag in DEBT_TAGS
            and "us-gaap:Liabilities" in self.ancestors(r)
            and current_key in r.values
            for r in face_rows
            if not r.tag.startswith("FinanceLease")
        ):
            return None

        def agree(a, b):
            return a.unit == b.unit and abs(a.value - b.value) <= (
                self.rounding_error(a) + self.rounding_error(b)
            )

        def proof(note):
            # A binding check, not another additive operand.
            return f"matched note {note.concept} (role {note.role}, context {', '.join(c.split('@', 1)[1] for c in note.contexts)}, value {note.value!r})"

        notes = [row for group in self.notes.values() for row in group]
        term = [
            a
            for r, a in face_items
            if not re.search(r"(?i)commercial paper|credit facilit", r.label)
        ]
        short = [(r, a) for r, a in face_items if a not in term]
        if not term:
            return None
        term_amount = _combine(term, "face carrying debt", term[0].role)
        if not term_amount:
            return None
        candidates = []

        for row in notes:
            explicit_total = row.tag in {
                "LongTermDebt",
                "DebtInstrumentCarryingAmount",
            } and re.fullmatch(
                r"(?i)(?:total carrying value of debt|carrying value of debt|"
                r"debt obligations, carrying amount|total debt)",
                row.label,
            )
            if not explicit_total:
                continue
            note = self.match(row, period)
            if not note or note.unit != term_amount.unit:
                continue
            if (len(term) == 1 and agree(term[0], note)) or note.value == term_amount.value:
                # 'Total debt' alone can be principal or noncurrent-only.
                # It needs an explicit carrying caption or a separate rollup.
                if row.label.lower() == "total debt":
                    continue
                if (
                    len(term) == 1
                    and not short
                    and face_items[0][0].label.lower() != "debt"
                    and row.label.lower() != "debt obligations, carrying amount"
                ):
                    continue
                if len(term) > 1 and not short:
                    continue
                annotations = [proof(note)]
                for face_row, face_value in short:
                    same = [
                        n
                        for n in notes
                        if n.concept == face_row.concept
                        and n.label.casefold() == face_row.label.casefold()
                        and (matched := self.match(n, period))
                        and agree(matched, face_value)
                    ]
                    if not same:
                        break
                    annotations.append(proof(self.match(same[0], period)))
                else:
                    candidates.append(([a for _, a in face_items], annotations))

        # Reconcile an explicit debt schedule across unamortized issuance
        # costs, maturities and a noncurrent balance tied to the face.
        if len(face_items) == 1:
            face = term[0]
            for _role, rows in self.notes.items():
                principal = self.unique(
                    [
                        r
                        for r in rows
                        if r.tag == "DebtInstrumentCarryingAmount"
                        and re.fullmatch(
                            r"(?i)total (?:debt|face value of long.term debt)", r.label
                        )
                    ],
                    period,
                )
                discount = self.unique(
                    [
                        r
                        for r in rows
                        if r.tag
                        == "DebtInstrumentUnamortizedDiscountPremiumAndDebtIssuanceCostsNet"
                    ],
                    period,
                )
                note_term = self.unique(
                    [
                        r
                        for r in rows
                        if r.tag in {"LongTermDebt", "LongTermDebtNoncurrent"}
                        and re.fullmatch(r"(?i)(?:total )?(?:long.term )?debt", r.label)
                    ],
                    period,
                )
                maturity = self.unique([r for r in rows if r.tag == "LongTermDebtCurrent"], period)
                paper = self.unique(
                    [
                        r
                        for r in notes
                        if r.tag == "CommercialPaper" and r.label.lower() == "commercial paper"
                    ],
                    period,
                )
                if (
                    not all((principal, discount, note_term, paper))
                    or not agree(face, note_term)
                    or len({a.unit for a in (face, principal, discount, paper)}) != 1
                    or paper.value < 0
                ):
                    continue
                if maturity and (maturity.unit != face.unit or maturity.value < 0):
                    continue
                if not maturity and note_term.concept != "us-gaap:LongTermDebt":
                    continue
                # Signed vs. magnitude-only discounts vary by filing. The
                # direction is determined by the reported rollup, not caption.
                carrying = face.value + (maturity.value if maturity else 0)
                if not any(
                    abs(principal.value + sign * discount.value - carrying)
                    <= sum(
                        self.rounding_error(a)
                        for a in (principal, discount, face) + ((maturity,) if maturity else ())
                    )
                    for sign in (-1, 1)
                ):
                    continue
                candidates.append(
                    (
                        [face, *([maturity] if maturity else []), paper],
                        [proof(principal), proof(discount), proof(note_term)],
                    )
                )

        if not candidates or len({sum(a.value for a in values) for values, _ in candidates}) != 1:
            return None
        amounts, annotations = candidates[0]
        if lease := self.note_finance_lease(period) or self.separate_face_lease(period):
            amounts = [*amounts, lease]
        elif any(
            (lease := self.match(row, period)) and lease.value
            for row in notes
            if row.tag == "FinanceLeaseLiability"
        ):
            return None
        name = "face and note reconciled carrying debt plus verified separate finance leases where disclosed"
        total = _combine(amounts, name, amounts[0].role, scope="note-reconciled debt")
        if total:
            return Amount(
                total.value,
                total.unit,
                total.start,
                total.end,
                total.concept,
                total.role,
                total.contexts,
                (*total.terms, *annotations),
                total.scope,
            )
        return None

    def separate_face_lease(self, period):
        """Check a separately presented combined lease line against both types."""
        for role, rows in self.notes.items():
            if "lease" not in role.lower():
                continue
            finance = self.unique([r for r in rows if r.tag == "FinanceLeaseLiability"], period)
            operating = self.unique([r for r in rows if r.tag == "OperatingLeaseLiability"], period)
            key = f"instant_{period[1]}"
            locations = {
                value.rsplit("#", 1)[-1]
                for r in rows
                if r.tag == "FinanceLeaseLiabilityStatementOfFinancialPositionExtensibleList"
                and isinstance(value := r.values.get(key), str)
                and "#" in value
            }
            face_rows = [
                r
                for r in self.rows["BalanceSheet"]
                if r.tag in locations
                and re.fullmatch(r"(?i)(?:total )?lease liabilities", r.label)
                and "us-gaap:Liabilities" in self.ancestors(r)
            ]
            face = self.unique(face_rows, period)
            if (
                finance
                and operating
                and face
                and finance.unit == operating.unit == face.unit
                and finance.value >= 0
                and operating.value >= 0
                and finance.value + operating.value == face.value
            ):
                return finance
        return None

    def note_debt(self, period, face_noncurrent):
        if len(face_noncurrent) != 1:
            return {}
        face = face_noncurrent[0]
        candidates = []
        for role, rows in self.notes.items():
            if not re.search(r"(?i)debt|borrow|creditarrangement", role):
                continue
            noncurrent = self.unique(
                [
                    r
                    for r in rows
                    if r.tag in {"LongTermDebtNoncurrent", "DebtInstrumentCarryingAmount"}
                    and re.fullmatch(r"(?i)(?:total )?long.term debt", r.label)
                ],
                period,
            )
            current = self.unique([r for r in rows if r.tag == "LongTermDebtCurrent"], period)
            if (
                not noncurrent
                or not current
                or noncurrent.value != face.value
                or noncurrent.unit != face.unit
            ):
                continue
            linked_current = bool(self.parents[role].get("us-gaap:LongTermDebtCurrent"))
            debt = _combine(
                [current, noncurrent], "note current + face-matched noncurrent carrying debt", role
            )
            if debt:
                all_total = self.unique(
                    [
                        r
                        for r in rows
                        if r.tag == "DebtInstrumentCarryingAmount"
                        and r.label.lower() == "total debt"
                    ],
                    period,
                )
                discount = self.unique(
                    [
                        r
                        for r in rows
                        if r.tag
                        == "DebtInstrumentUnamortizedDiscountPremiumAndDebtIssuanceCostsNet"
                    ],
                    period,
                )
                covers_all = bool(
                    all_total
                    and all_total.unit == debt.unit
                    and (
                        all_total.value == debt.value
                        or discount
                        and all_total.value - discount.value == debt.value
                    )
                )
                if linked_current or covers_all:
                    candidates.append((debt, covers_all))
        if not candidates or len({(debt.value, debt.unit) for debt, _ in candidates}) != 1:
            return {}
        debt, covers_all = candidates[0]
        short = self.unique(
            [
                r
                for rows in self.notes.values()
                for r in rows
                if r.tag == "ShortTermBorrowings"
                and re.fullmatch(r"(?i)short.term (?:debt|borrowings?)", r.label)
            ],
            period,
        )
        output = {"debt": debt, "all_debt": covers_all}
        if short and short.unit == debt.unit:
            output["short_debt"] = short
        return output

    def note_finance_lease(self, period):
        candidates = []
        for role, rows in self.notes.items():
            if not re.search(r"(?i)lease", role):
                continue
            current = self.unique(
                [r for r in rows if r.tag == "FinanceLeaseLiabilityCurrent"], period
            )
            noncurrent = self.unique(
                [r for r in rows if r.tag == "FinanceLeaseLiabilityNoncurrent"], period
            )
            total = self.unique([r for r in rows if r.tag == "FinanceLeaseLiability"], period)
            key = f"instant_{period[1]}"
            locations = [
                r.values.get(key)
                for r in rows
                if r.tag
                in {
                    "FinanceLeaseLiabilityCurrentStatementOfFinancialPositionExtensibleList",
                    "FinanceLeaseLiabilityNoncurrentStatementOfFinancialPositionExtensibleList",
                }
            ]
            if not (
                current
                and noncurrent
                and total
                and len(locations) == 2
                and all(
                    isinstance(v, str) and re.search(r"(?i)liabilit", v) and "debt" not in v.lower()
                    for v in locations
                )
            ):
                continue
            summed = _combine([current, noncurrent], "finance lease liabilities", role)
            if summed and summed.unit == total.unit and summed.value == total.value:
                candidates.append(total)
        if candidates and len({(a.unit, a.value) for a in candidates}) == 1:
            return candidates[0]
        return None
