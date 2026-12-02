# E-shop Assistant

A local chat assistant for an online shop selling electronics and clothing. It answers customer
questions about **products**, **the shop's rules** (delivery, payment, returns) and **EU consumer law**,
using only its own documents and the shop ontology. Every answer cites its sources, and when the
documents do not contain the answer, the assistant says it does not know instead of guessing.

Everything runs locally on a CPU laptop: the language model `qwen3.5:4b` and the embeddings `bge-m3`
in Ollama, the reranker `bge-reranker-v2-m3` in Python, the web chat in Streamlit.

## Data

The knowledge base has 10 PDF documents in three categories plus the shop ontology
(36 ontology cards + 839 PDF chunks = 875 searchable documents).

| Category | Documents | Example questions |
|---|---|---|
| **Products** | Apple environmental reports for MacBook Pro 16 and iPhone 15 Pro, Nike Impact Report FY21 | *What is the carbon footprint of the iPhone 15 Pro?* <br> *What are Nike's targets for reducing carbon emissions?* |
| **EU consumer law** | Consumer Rights Directive, Sale of Goods Directive, Omnibus Directive, GDPR, ePrivacy Directive, General Product Safety Regulation | *How many days does a consumer have to withdraw from an online purchase?* <br> *What must a shop show when it announces a price reduction?* |
| **Shop rules** | E-Shop Demo terms and return policy (fictional, written for this project) | *Is delivery free?* <br> *Which payment methods does the shop accept?* |
| **Ontology** | `eshop-ontology.owl`: products, brands, prices, price tiers, a customer and an order | *How much does the MacBook Pro 16 cost?* <br> *What did Customer Maksym order?* |

The EU documents come from the EU Publications Office. The Apple and Nike PDFs are not in this
repository (copyright); download them into `data/raw/pdfs/` under these names:

| File name | Download |
|---|---|
| `apple_macbook_pro_16_environmental_report_2023.pdf` | [apple.com](https://www.apple.com/environment/pdf/products/notebooks/16-inch_MacBook_Pro_PER_Oct2023.pdf) |
| `apple_iphone_15_pro_environmental_report_2023.pdf` | [apple.com](https://www.apple.com/environment/pdf/products/iphone/iPhone_15_Pro_and_iPhone_15_Pro_Max_Sept2023.pdf) |
| `nike_impact_report_fy21_executive_summary.pdf` | [about.nike.com](https://media.about.nike.com/files/a9da025c-fc41-486c-99df-bfb41bef2d41/FY21-NIKE-Impact-Report_Executive-Summary-3.pdf) |

## Ontology

The search works with text, but the ontology is a graph. Therefore every class and individual of the
ontology is turned into a short text **fact card**, which is indexed together with the PDF chunks.

In the ontology, the product MacBook Pro 16 is a class described by OWL restrictions (Protégé syntax):

```
MacBook_Pro_16  SubClassOf  Featured_Products
MacBook_Pro_16  SubClassOf  hasManufacturer some Apple
MacBook_Pro_16  SubClassOf  isProductType some Laptops
MacBook_Pro_16  SubClassOf  belongsToPriceTier some Premium_Range
MacBook_Pro_16  SubClassOf  countryOfOrigin value "USA"
MacBook_Pro_16  SubClassOf  price value 2499
```

`src/ingest_ontology.py` reads these restrictions with rdflib and writes this card:

```
Ontology class: MacBook Pro 16 (id: MacBook_Pro_16)
is a: Featured Products
belongs to price tier: Premium Range
has manufacturer: Apple
is product type: Laptops
country of origin: USA
price: 2499 EUR
```

Additional cards:
- **Order card:** the card of an order also contains the facts of the ordered product, so
  *"What did Customer Maksym order and how much did it cost?"* is answered from one card.
- **Catalogue overview:** all products with prices in one card, for questions like *"Which products cost less than 600 EUR?"*.
- **Schema:** all relations of the ontology.

## How it works

```
INDEXING (once, src/build_index.py)
  10 PDFs ──> text ──> chunks of 1500 characters ──┐
                                                   ├──> embeddings (bge-m3) ──> FAISS index
  ontology ──> 36 fact cards ──────────────────────┘                            + texts for BM25

ANSWERING (every question, src/app.py -> src/rag.py)
  question
     ├──> BM25 (keyword search)    top 10 ──┐
     └──> FAISS (meaning search)   top 10 ──┴──> RRF fusion ──> reranker ──> top 3 chunks
                                                                               │
                         nothing relevant (score < 0.01)? ──> "I don't know"   │
                                                                               ▼
                         prompt: rules + 3 numbered chunks + question ──> qwen3.5:4b
                                                                               │
                                                                               ▼
                                                         answer with citations [1][2] + sources
```

- **BM25** finds exact words and names (*Order 001*, *Galaxy S24*).
- **FAISS** finds text with the same meaning, also across languages (a Ukrainian question finds English text).
- **RRF** (Reciprocal Rank Fusion) merges both result lists.
- **Reranker** reads the question and each candidate together and scores how well it answers the question (0 to 1).

## Evaluation

20 test questions (`eval/questions.jsonl`): 19 with a known source and 1 off-topic question.
The metric **hit@3** says how often the correct source is among the 3 chunks given to the model.
During development each retrieval stage was tested separately:

| Retrieval variant | hit@3 |
|---|---|
| BM25 only | 15/19 = 79% |
| FAISS only | 19/19 = 100% |
| BM25 + FAISS + RRF | 18/19 = 95% |
| **BM25 + FAISS + RRF + reranker (final)** | **19/19 = 100%** |

- BM25 alone fails on the Ukrainian question and on paraphrased questions.
- The reranker puts the correct chunk first and rejects the off-topic question
  (*"What is the weather in Bratislava today?"* → 0 chunks → "I don't know").
- Average answer time: **31.7 s** on CPU (Intel Core Ultra 7 255H). The answers are in `eval/answers_qwen3.5_4b.md`.

## Run

```
ollama pull qwen3.5:4b
ollama pull bge-m3
pip install -r requirements.txt
python src/build_index.py      # once (~11 min)
streamlit run src/app.py       # web chat at http://localhost:8501
python src/run_eval.py         # evaluation
```
