Quick Predict takes one structure and returns the result of each measurement. The result is shown on the page only and is not saved.

## Entering a structure

Open [Quick Predict](/analyze) and enter a structure in one of three ways:

- **SMILES.** Paste or type the string, or choose an example. Switch to **List** to submit several strings, one SMILES per line. A faulty line is reported by its position and the other lines still run.
- **Draw.** Draw the structure, then choose **Use the drawn SMILES**.
- **Image.** Upload an image of one structure to extract its SMILES. Recognition is only a guess: check the string and correct it before analysing. If the deployment has recognition turned off, the tab says so.

Press **Ctrl + Enter** (or **⌘ + Enter**) to analyse without leaving the keyboard.

## Choosing measurements

The **Measurement** section lists what this deployment serves. Each measurement runs separately, with its own model. A measurement that is not served still appears in the list, locked.

**Advanced options** lets you choose the model for each measurement or compare several models on the same molecule. Each model keeps its own result. Users with the expert role can override the hERG threshold; the backend refuses if your identity does not have that role.

## Keeping a result

Results in Quick Predict are not saved. When you need to keep one, use the bar at the bottom of the results:

- **Save to a new session** opens a session carrying the same molecule and options, and runs the analysis there.
- **Ask the agent about the results** does the same and leaves a question in the chat box, not yet sent.
