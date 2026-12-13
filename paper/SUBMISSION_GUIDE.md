# Assignment 3: submission guide

Files in this folder:

| File | What it is |
|---|---|
| `main.tex` | Full manuscript (Springer Nature `sn-jnl` template, numbered references) |
| `refs.bib` | References (BibTeX); 27 are cited in the paper |
| `figures/*.png` | 5 figures, drawn from the project's own results |
| `make_figures.py` | Recomputes every number and figure from `runs/` (`.venv\Scripts\python.exe paper\make_figures.py`) |
| `results.json` | All computed numbers, for checking the tables |

## (a) Venue: Signal, Image and Video Processing (SIViP), Springer Nature

Why this venue:
- **Scope:** image and video processing, including video analysis and recognition. Our paper (video classification with state-space models) fits that scope.
- **Template:** uses the standard Springer Nature template, the same one `main.tex` uses.
- **Fees:** hybrid journal. Subscription publication should cost nothing; open access is optional and paid. **Check the fee policy on the journal page.**

You must verify the indexing yourself and keep screenshots (the assignment requires this):
1. **Web of Science Master Journal List:** https://mjl.clarivate.com/ → search "Signal Image and Video Processing" → screenshot the entry showing **Science Citation Index Expanded** (or ESCI) and the ISSN.
2. **Scopus Sources:** https://www.scopus.com/sources → search the title → screenshot the entry showing coverage years and that it is **active** (not discontinued).
3. On the journal homepage (https://link.springer.com/journal/11760), copy for your report: publisher, ISSN, aims and scope, and the link to **Submission guidelines**.

If the journal is **not** listed as active in either database, don't use it. A backup with the same template is *The Visual Computer* (Springer); check it the same way.

## (b) Format: what to check in the author guidelines
Open **Submission guidelines** on the journal page and confirm each item:
- Manuscript type (Original Article), **page or word limit**, abstract length (ours is about 280 words, structured). If the limit is 250 words or the abstract must be unstructured, shorten it.
- **Reference style:** `main.tex` uses `sn-mathphys-num` (numbered). If the journal asks for author–year, change `sn-mathphys-num` to `sn-basic` on line 4.
- **Required declarations:** `main.tex` already contains Funding, Competing interests, Ethics, Consent, Data availability, Code availability, Author contributions and an AI-tools statement.
- **Figure format:** PNG at 300 dpi is usually fine; the guidelines may ask for EPS or TIFF at submission.

## (f) Build the PDF (Overleaf; no LaTeX is installed on this PC)
1. Download the official **Springer Nature LaTeX template** from the author guidelines page, or in Overleaf choose *New project → Templates → "Springer Nature LaTeX Template"*.
2. Replace its main `.tex` with our `main.tex`, and upload `refs.bib` and the `figures/` folder.
3. Compile with **pdfLaTeX**. Fix any warnings, check every table fits the page, and download the PDF.
4. The `.zip` of the Overleaf project is your **editable source**.

## Fill in before submitting
Search `main.tex` for these placeholders:
- `CORRESPONDING-AUTHOR-EMAIL`: the corresponding author's university email.
- `AUTHOR-CONTRIBUTIONS`: who did what (all three of you must agree).
- `AI-TOOLS-STATEMENT`: Springer Nature requires AI-assisted writing to be declared. State honestly which tools you used and for what.
- Check every author name and the affiliation spelling.

## Submit (each step is done by you, not by Claude)
1. On the journal page, click **Submit manuscript**, and create or log into the submission-system account.
2. Choose article type *Original Article*, then enter the title, abstract, keywords, all three authors and the corresponding author.
3. Upload the PDF, the source files and the figures; answer the declaration questions.
4. Approve the built PDF and **submit**.
5. Screenshot the confirmation page (journal name, manuscript title, submission ID, date) and save the confirmation email.

## Package for Google Classroom
File name: `Deep Learning_CS455_Assignment3_GroupNo_Topic.pdf` (put in your group number and topic).
Include in the ZIP:
- [ ] Final manuscript PDF + editable source (Overleaf ZIP)
- [ ] Exact copy of the PDF the journal system generated
- [ ] Submission screenshot or confirmation email
- [ ] Web of Science MJL and Scopus screenshots
- [ ] Links: author guidelines and template, plus code https://github.com/Mudassarhussa1998/ActionDetection

## Honesty notes (please read)
- Every number in the paper comes from `runs/` via `make_figures.py` or from the project reports. FuseMamba-VD's numbers are quoted from its paper and labelled as such.
- The paper states openly that RWF-2000 and DVD were **not** used, that the gates did not learn, and that the ablation variants were **not trained**. Don't remove these statements, and don't add numbers you didn't measure.
- Assignment 2 left the checkpoint reproduction (Level 1) unfilled. The paper therefore compares against the **published** FuseMamba-VD numbers, not a reproduced run.
- Check every reference against the original source (DOI or publisher page) before submitting. Fix any author name or page number that differs.
- All group members must read and understand the paper (assignment rule).
