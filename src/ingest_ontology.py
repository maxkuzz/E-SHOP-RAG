"""Ontology (OWL, RDF/XML exported from Protege) -> text "fact cards" for the RAG index.

Approach "verbalization": every class and individual becomes one short text document, which is then
indexed together with the PDF chunks (BM25 + FAISS).

Important detail of this ontology: products are modelled as OWL *classes*, and their facts are
owl:Restriction axioms, e.g.  MacBook_Pro_16  subClassOf  (hasManufacturer some Apple).
So for every class we read its subClassOf restrictions (onProperty + someValuesFrom/hasValue),
not plain triples like "MacBook_Pro_16 hasManufacturer Apple".

Run alone to print all cards:  python src/ingest_ontology.py
"""
import re
from collections import defaultdict

from langchain_core.documents import Document
from rdflib import BNode, Graph, Literal, OWL, RDF, RDFS
from rdflib.collection import Collection

from config import ONTOLOGY_FILE


def local(uri) -> str:
    """'http://...#MacBook_Pro_16' -> 'MacBook_Pro_16'"""
    return str(uri).split("#")[-1]


def label(uri) -> str:
    """'MacBook_Pro_16' -> 'MacBook Pro 16' (with spaces, so BM25 matches the words of a question)"""
    return local(uri).replace("_", " ")


def words(prop) -> str:
    """'hasManufacturer' -> 'has manufacturer'"""
    return re.sub(r"(?<!^)(?=[A-Z])", " ", local(prop)).lower()


def value_text(v) -> str:
    return str(v) if isinstance(v, Literal) else label(v)


def restriction_fact(g: Graph, r) -> tuple[str, str] | None:
    """owl:Restriction blank node -> ('has manufacturer', 'Apple')"""
    prop = g.value(r, OWL.onProperty)
    val = g.value(r, OWL.someValuesFrom) or g.value(r, OWL.hasValue) or g.value(r, OWL.allValuesFrom)
    if prop is None or val is None or isinstance(val, BNode):
        return None  # numeric ranges (datatype restrictions) are read by price_range()
    return words(prop), value_text(val)


def price_range(g: Graph, cls) -> str | None:
    """Price tiers are defined as  price some int[>= a]  and  price some int[< b]  ->  'a to b-1'."""
    bounds = {}
    for eq in g.objects(cls, OWL.equivalentClass):
        inter = g.value(eq, OWL.intersectionOf)
        if inter is None:
            continue
        for r in Collection(g, inter):
            datatype = g.value(r, OWL.someValuesFrom)
            facets = g.value(datatype, OWL.withRestrictions) if datatype is not None else None
            if facets is None:
                continue
            for facet in Collection(g, facets):
                for p, o in g.predicate_objects(facet):
                    bounds[local(p)] = int(o)
    if "minInclusive" in bounds and "maxExclusive" in bounds:
        return f"{bounds['minInclusive']} to {bounds['maxExclusive'] - 1}"
    return None


def class_facts(g: Graph, cls) -> dict[str, list[str]]:
    facts = defaultdict(list)
    for parent in g.objects(cls, RDFS.subClassOf):
        if isinstance(parent, BNode):
            fact = restriction_fact(g, parent)
            if fact:
                facts[fact[0]].append(fact[1])
        else:
            facts["is a"].append(label(parent))
    for sub in g.subjects(RDFS.subClassOf, cls):
        if not isinstance(sub, BNode):
            facts["subclasses"].append(label(sub))
    rng = price_range(g, cls)
    if rng:
        facts["price range"].append(f"{rng} EUR")
    for other in g.objects(cls, OWL.disjointWith):
        facts["disjoint with"].append(label(other))
    return facts


def render(title: str, facts: dict[str, list[str]]) -> str:
    # the ontology stores prices as plain integers; without the currency the LLM guesses "$"
    return "\n".join([title] + [f"{k}: {', '.join(sorted(v))}{' EUR' if k == 'price' else ''}"
                                for k, v in facts.items()])


def individual_card(g: Graph, ind) -> str:
    facts = defaultdict(list)
    lines = []
    for p, o in g.predicate_objects(ind):
        if p != RDF.type:
            facts[words(p)].append(value_text(o))
            if (o, RDF.type, OWL.NamedIndividual) in g:
                # one hop further in the graph: Order 001 -> MacBook Pro 16 Item -> its class facts (price...)
                for t in g.objects(o, RDF.type):
                    if t != OWL.NamedIndividual and (linked := class_facts(g, t)):
                        lines.append(render(f"facts of linked {label(o)} (a {label(t)}):", linked))
        elif o != OWL.NamedIndividual:
            facts["is a"].append(label(o))
            # copy the facts of the individual's class, so e.g. the order item also carries the price
            cls = class_facts(g, o)
            if cls:
                lines.append(render(f"facts of class {label(o)}:", cls))
    # incoming links: "Customer Maksym places order Order 001"
    related = [f"{label(s)} {words(p)} {label(ind)}" for s, p in g.subject_predicates(ind)
               if (s, RDF.type, OWL.NamedIndividual) in g]
    if related:
        facts["related"] = related
    return "\n".join([render(f"Ontology individual: {label(ind)} (id: {local(ind)})", facts)] + lines)


def schema_card(g: Graph) -> str:
    lines = ["Ontology schema of the e-shop: relations between classes (object properties)"]
    for p in sorted(g.subjects(RDF.type, OWL.ObjectProperty), key=local):
        dom, rng = g.value(p, RDFS.domain), g.value(p, RDFS.range)
        if isinstance(dom, BNode):  # domain given as a union of classes
            union = g.value(dom, OWL.unionOf)
            dom_text = " or ".join(label(c) for c in Collection(g, union)) if union else "?"
        else:
            dom_text = label(dom) if dom else "?"
        line = f"- {local(p)} ({words(p)}): {dom_text} -> {label(rng) if rng else '?'}"
        if (inv := g.value(p, OWL.inverseOf)) is not None:
            line += f"; inverse of {local(inv)}"
        if (comment := g.value(p, RDFS.comment)) is not None:
            line += f"; comment: {comment}"
        lines.append(line)
    data_props = sorted(local(p) for p in g.subjects(RDF.type, OWL.DatatypeProperty))
    lines.append("Data properties: " + ", ".join(data_props))
    return "\n".join(lines)


def overview_card(g: Graph, products: list) -> str:
    """One table with all products, so questions like 'what costs less than 600?' get every price at once."""
    lines = ["Product catalogue overview of the e-shop (all featured products, prices in EUR):"]
    for p in sorted(products, key=local):
        f = class_facts(g, p)
        lines.append(
            f"- {label(p)}: manufacturer {', '.join(f['has manufacturer'])}; "
            f"type {', '.join(f['is product type'])}; price tier {', '.join(f['belongs to price tier'])}; "
            f"price {', '.join(f['price'])} EUR; country of origin {', '.join(f['country of origin'])}"
        )
    return "\n".join(lines)


def load_ontology_docs() -> list[Document]:
    g = Graph().parse(str(ONTOLOGY_FILE), format="xml")
    doc = lambda text, entity: Document(page_content=text, metadata={"source": "ontology", "entity": entity})

    classes = [c for c in g.subjects(RDF.type, OWL.Class) if not isinstance(c, BNode)]
    docs = [doc(render(f"Ontology class: {label(c)} (id: {local(c)})", class_facts(g, c)), local(c))
            for c in sorted(classes, key=local)]
    docs += [doc(individual_card(g, i), local(i))
             for i in sorted(g.subjects(RDF.type, OWL.NamedIndividual), key=local)]
    products = [c for c in classes if any(local(p) == "Featured_Products" for p in g.objects(c, RDFS.subClassOf))]
    docs.append(doc(overview_card(g, products), "catalogue_overview"))
    docs.append(doc(schema_card(g), "schema"))
    return docs


if __name__ == "__main__":
    cards = load_ontology_docs()
    for c in cards:
        print(c.page_content, end="\n\n")
    # self-check: the restriction-based facts of a product were read correctly
    mac = next(c for c in cards if c.metadata["entity"] == "MacBook_Pro_16").page_content
    assert "Apple" in mac and "2499" in mac and "Laptops" in mac, mac
    order = next(c for c in cards if c.metadata["entity"] == "Order_001").page_content
    assert "Customer Maksym" in order and "2499" in order, order  # incl. the price of the linked item
    print(f"OK: {len(cards)} ontology cards")
