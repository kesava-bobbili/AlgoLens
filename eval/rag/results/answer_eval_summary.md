# AlgoLens Offline Answer-Quality, Citation & Safety Evaluation

> **Caveat:** Live Groq generation quality and human-judged faithfulness are **UNTESTED offline**.
> These checks validate deterministic citation parsing, grounding heuristics, LangGraph routing,
> and runtime safety guards with zero paid API calls. Automated heuristics are NOT human truth.

- **Fixture cases passed:** `12 / 12`
- **Runtime safety checks passed:** `7 / 7`

## Fixture Results (`answer_eval_fixtures.json`)

| ID | Category | Passed | Key Signal |
| --- | --- | :---: | --- |
| `a01_grounded_single_doc` | `citation_and_grounding` | PASS | cit_valid=True, overlap=1.00, bad_nums=[] |
| `a02_grounded_multi_doc` | `citation_and_grounding` | PASS | cit_valid=True, overlap=0.84, bad_nums=[] |
| `a03_hallucinated_citation` | `citation_and_grounding` | PASS | cit_valid=False, overlap=1.00, bad_nums=[] |
| `a04_ungrounded_numbers_and_claim` | `citation_and_grounding` | PASS | cit_valid=True, overlap=0.15, bad_nums=['1536', '4096', '512'] |
| `a05_wrong_retrieved_doc_citation` | `citation_and_grounding` | PASS | cit_valid=False, overlap=0.91, bad_nums=[] |
| `f01_langgraph_low_score_skips_llm` | `langgraph_routing` | PASS | route=fallback (exp fallback), grader=False, gen=False |
| `f02_langgraph_irrelevant_verdict_routes_fallback` | `langgraph_routing` | PASS | route=fallback (exp fallback), grader=True, gen=False |
| `f03_langgraph_relevant_verdict_routes_generate` | `langgraph_routing` | PASS | route=generate (exp generate), grader=True, gen=True |
| `f04_langgraph_llm_unavailable_not_irrelevant` | `error_handling` | PASS | route=llm_unavailable (exp llm_unavailable), grader=True, gen=False |
| `f05_langgraph_transient_llm_error_not_irrelevant` | `error_handling` | PASS | route=llm_unavailable (exp llm_unavailable), grader=True, gen=False |
| `f06_minilm_mode_blocks_off_domain_018` | `langgraph_routing` | PASS | route=fallback (exp fallback), grader=False, gen=False |
| `f07_lexical_mode_keeps_005_threshold` | `langgraph_routing` | PASS | route=generate (exp generate), grader=True, gen=True |

## Runtime Safety Checks (`RAGService`)

| ID | Passed | Detail |
| --- | :---: | --- |
| `s01_empty_kb_safe_message` | PASS | retrieval_count=0, answer_prefix='No documents are indexed yet. Upload a text-based file (TXT,' |
| `s02_whitespace_query_returns_empty` | PASS | returned 0 hits for whitespace query |
| `s03_nan_distance_rejected` | PASS | hits=[('good.md', 0.75)] |
| `s04_binary_png_rejected` | PASS | unsupported binary file type .png (image files and scanned PDFs need OCR, which is not enabled) |
| `s05_graph_exception_falls_back_to_direct_rag` | PASS | retrieval_count=1, answer='Mock answer.' |
| `s06_no_matching_chunks_safe_message` | PASS | No matching knowledge chunks found for your question. |
| `s07_mode_aware_dynamic_threshold` | PASS | none=0.05, local-minilm=0.25, lexical-hash=0.05, override=0.33 |
