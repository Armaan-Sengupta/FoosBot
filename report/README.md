# FoosBot MTE 481 Final Report (LaTeX)

Build (TeX Live with `latexmk`, `IEEEtran`):

```sh
cd report
latexmk main.tex      # -> main.pdf
latexmk -c            # clean build files
```

Layout

- `main.tex` — preamble, title page, front lists, chapter includes.
- `macros.tex` — `\actionreq{...}` (red ACTION REQUIRED box) and `\tbd{...}` (inline red marker); both feed the
  *List of Action Items* at the front. Delete a call when the item is resolved. `\todo{...}` is an alias of `\actionreq`.
- `chapters/` — one file per chapter / appendix.
- `figures/` — images referenced as `figures/<name>` and labelled `fig:<name>`.
- `references.bib` — IEEE style (`IEEEtran.bst`), cite with `\cite{key}`.

Conventions: every equation, figure, table and section has a `\label`; reference with `\eqref{eq:...}`,
`\ref{fig:...}`, `\ref{tab:...}`, `\ref{sec:...}` (never hard-code numbers). Worked math uses `align`, one step per
line, with `\nonumber` on intermediate steps and the label on the final line.
