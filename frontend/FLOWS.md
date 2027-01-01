# Workbench checks

Use the local Playwright story API, not a live research session. These
checks run against the Vite app and never spend an inference request.

## Choose a subject and submit a question

- Start in "Story workspace" with two screenings. Choose EGFR or ABL1, check the
  displayed activity, send a question and verify that its run keeps that target.
- Open the case board. Switching the target changes the case; earlier findings
  and new changes stay separate. A phone and keyboard can reach the selector.
- In a fresh session, try an example, paste a structure, preview an image and
  open the drawing dialog. A preview must not send a message.
- When the assistant asks which kind of confusion is meant, submit "2" or
  "all three". The request must preserve that reply as text, with no molecule.

## Inspect an answer

- Open a citation, reload its deep link and check the quoted table row. A
  refused full text must explain the access limit rather than show an empty page.
- Check reviewed, repaired and older answers, then open the draft history.
  Draft text stays behind "View the content of this version", never in the transcript.
- On a withheld turn, click "See why →" and check the "Release" tab.
  A nonempty confirmed-fact list retains its count and needed input. An empty
  list must say "No well-founded fact to publish yet" in chat and the run
  inspector, with no completed publication step. A server coverage note is
  not a scientific finding. Verify at desktop and 375 px.

## Adjacent paths

- From the navigation rail open predictions, documents, sessions, command
  palette and theme control. Try a single entry, image and batch; inspect
  limitations and atom attribution, then carry a result into a session.
- Open "Export PDF" in a new tab. Check the question, analysis and answer on
  paper, including figures and the difference between manual and auto-print.
