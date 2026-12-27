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

## 2. Qwen scored lower on my Mac than on Kaggle (Dec 27, 2026)

- **Symptom:** the same Qwen 1.5B, with the same prompt and 5 examples, scored strict F1 0.17 on my Mac and 0.27 on Kaggle, on the same 99 validation sentences. It returned 171 pairs instead of 101, and most of the extra ones were wrong.
- **Possible causes:** two things had changed at once: the app running the model (PyTorch to Ollama) and the compression (none to 4-bit).
- **How I found it:** I changed only one thing. I stayed in Ollama with the same settings and used the 8-bit version.
- **Result:** 8-bit scored 0.27, and 95 of 99 answers were exactly the same as on Kaggle. With 4-bit, only 44 were the same.
- **Cause:** the 4-bit compression, not Ollama.
- **Fix:** the agent uses the 8-bit version. It needs about 1.8 GB of memory instead of 1.1 GB, and 0.84 s per sentence instead of 0.70 s.
- **Still open:** 99 sentences is a small sample. The fine-tuned model may react differently, so I'll check it again after training.

## 3. The Singulair answer left out its most important side effect (Dec 27, 2026)

- **Symptom:** asked for the side effects of Singulair, the agent answered only "headache". Earlier runs also listed neuropsychiatric effects, which have an FDA boxed warning. Nothing crashed, and the paper ID was real.
- **My two guesses:** Gemini picked different papers, or my stricter prompt made it drop real effects.
- **How I found it:** I ran the question 4 more times and compared those runs with the bad one in LangSmith.
- **Cause:** the search found 20 papers, but Gemini gave `extract_ades` only 2 instead of 5, and neither was about psychiatric effects. So Qwen never saw the evidence, and my stricter prompt was not the reason.
- **Fix:** if fewer than 5 papers are sent, the tool now tells Gemini to send more before answering.
- **Test:** `test_too_few_papers_asks_for_more`. I also repeated the bad run with the same 2 papers: Gemini sent 3 more and found the missing effect.
- **What didn't work:** I also told Gemini in the prompt to pick papers about different side effects. 2 of 4 runs then missed the psychiatric papers even with 5 papers, compared with 0 of 4 before, so I removed that change. 4 runs are too few to be sure it was the reason.
- **Still open:** with 5 of 20 papers, the answer depends on which ones Gemini picks. The behaviour tests will show how often that matters, and whether reading more papers is worth the extra time.
