# Debugging log

Real failures found while building the agent: what I saw, why it happened, and how I fixed it.

## 1. A misspelled drug still returned papers (Dec 25, 2026)

- **Symptom:** searching `azithromycn hearing loss` (misspelled) returned 3 papers, but their titles were about hearing loss in general, not the drug. Nothing crashed, and the tool said "3 papers found".
- **How I found it:** I tried several misspellings and read the titles, not just the number of papers.
- **Cause:** PubMed skipped the word it didn't know and searched only for "hearing loss". Its reply listed the skipped word under `errorlist`, but the tool ignored that part.
- **Why it matters:** the agent could blame the drug for something those papers never say, with real paper IDs that make it look right.
- **Fix:** `search_pubmed` now reads the unknown words and warns the LLM to check the spelling and search again.
- **Test:** `test_misspelled_drug_gives_a_warning` in `tests/test_agent_tools.py`, using PubMed's real reply.
- **Still open:** it is only a warning, so the LLM could ignore it. The evidence step will accept only sentences that name the drug.
