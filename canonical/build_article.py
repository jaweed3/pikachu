#!/usr/bin/env python3
"""Mirror acta/main.tex as a standalone article (paper.tex) from the same canonical source."""

from __future__ import annotations

import shutil
from pathlib import Path

s = Path("acta/main.tex").read_text()
s = s.replace("\\documentclass[eprint]{actapoly}", "\\documentclass[11pt]{article}\n\\usepackage[margin=1in]{geometry}\n\\usepackage[hidelinks]{hyperref}")
s = s.replace("\\correspondingauthor[F. J. A. Mumtaz]{Fatih Jawwad Al Mumtaz}{unida}{fatihalmumtaz76@student.cs.unida.gontor.ac.id}",
              "\\author{Fatih Jawwad Al Mumtaz \\\\ Universitas Darussalam Gontor, Department of Informatics Engineering}")
s = s.replace("\\institution{unida}{Universitas Darussalam Gontor, Faculty of Science and Technology, Department of Informatics Engineering, Jl. Raya Siman km 6, Demangan, Siman, 63471 Ponorogo, East Java, Indonesia}\n", "")
s = s.replace("\\keywords{TinyML, poultry respiratory audio, leakage-safe evaluation, grouped cross-validation, calibration, ESP32-S3}", "")
s = s.replace("\\begin{acknowledgements}", "\\section*{Acknowledgments}")
s = s.replace("\\end{acknowledgements}", "")
s = s.replace("\\bibliographystyle{actapoly}", "\\bibliographystyle{plain}")
Path("paper.tex").write_text(s)
shutil.copy2("acta/refs.bib", "refs.bib")
print("wrote paper.tex + refs.bib from canonical acta/main.tex")
