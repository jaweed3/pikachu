# Acta Polytechnica submission package

Prepared 2026-12-26 against the official Guide for Authors 2024 and LaTeX template 2024.

- `main.pdf`: review version for OJS Step 2. 6 pages, within the recommended 6-15.
- `../acta-submission-source.zip`: source files for OJS Step 4 (main.tex, refs.bib, actapoly.cls, actapoly.bst, figs/).
- Abstract: 192 words (limit 200), no citations.
- Keywords: 6 phrases (allowed 3-8).
- Sections: Introduction (with Related work), Materials and methods, Results, Discussion, Conclusions, Acknowledgements, References.
- References: 26 entries in actapoly style, numbered in citation order, DOI included where available. Author lists completed from Crossref records on 2026-12-26.
- Author: Fatih Jawwad Al Mumtaz, Universitas Darussalam Gontor affiliation with postal address, corresponding email fatihalmumtaz76@student.cs.unida.gontor.ac.id.
- Acknowledgements include no-funding statement, generative AI use declaration, and data/code availability with Zenodo DOI 10.5281/zenodo.25643076.

## Changes from paper.tex during the port

- Abstract rewritten from about 290 to 192 words.
- 64.1 KB clarified as int8 weights; exported TFLite file is 92.8 KB including graph and metadata.
- Identical desktop/Pi 5 RSS values (200.8 MB both) removed because no raw measurement record was found in the repo to verify which value was correct. Latency values kept.
- Tables converted to full-width floats for the two-column template.

## Suggested reviewers for OJS

Independent, topic experts, institutional emails found in their published articles:

1. Junxian Huang, Nanjing Agricultural University, jim@njau.edu.cn (SmartEars creator; note dataset relationship for the editor).
2. Suresh Neethirajan, Dalhousie University, Sureshraja@dal.ca (poultry vocalization; creator of the laying-hen stress dataset used for transfer).
3. Halleluyah O. Aworinde, Bowen University, aworinde.halleluyah@bowen.edu.ng (TinyML poultry health, PVSDD dataset).
4. Ramasamy Srinivasagan, King Faisal University, rsamy@kfu.edu.sa (TinyML poultry vocalization).

## Still needed before submitting

- Fatih final read of main.pdf and approval to submit.
- OJS account registration at ojs.cvut.cz (ORCID recommended, not required for non-CTU authors).
- Similarity self-check if desired; the journal runs SimilarityCheck itself.
