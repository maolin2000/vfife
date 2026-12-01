# Contributing

Reports of wrong results, crashes and unhelpful error messages are the most useful contribution:
open an [issue](https://github.com/maolin2000/vfife/issues) with the smallest case that shows the
problem (the bug report form asks for what is needed).

## Code

Changes are welcome, but please open an issue first and describe what you want to change: vfife
keeps one implementation of each feature behind one interface, and the place a change belongs is
often not the place where the problem shows.

A change is accepted with

- a test that fails without it: a closed-form result or a hand-checkable case, not only a
  comparison with another program;
- the fast test layer passing: `pip install -e ".[dev,plot,cpu,paraview]"`, then
  `pytest -n 4 -m "not slow and not heavy"`;
- the case, result and checkpoint formats and the Python API unchanged, or the change argued in
  the issue (they are stable within a major version);
- an entry under `[Unreleased]` in `CHANGELOG.md`.

Each public release is one commit; an accepted pull request is merged into the next release and
credited in the changelog.

## Comment and documentation style

Comments, docstrings and documents describe the code as it is now.

- A comment says why the code does what it does; what it does is in the code. Keep formulas,
  units and references to papers and codes of practice.
- Describe present behaviour. Write "this is refused, so that ..." or "otherwise ... would ...",
  not the story of how a defect was found or what an earlier version did. Version history
  belongs in `CHANGELOG.md` only.
- No headings in capitals inside comments: write a sentence, with the first word capitalised.
- No em dashes. Use a comma, a colon or parentheses (a table cell that has no value may hold a
  dash).
- An explanation longer than about five lines is usually better as one to three sentences.
- Plain English, in short declarative sentences. Avoid filler such as "Note that",
  "Importantly" or "crucially".
- One sentence per changelog item where possible.

## Licence

By contributing you agree that your contribution is licensed under the MIT licence of this
repository.
