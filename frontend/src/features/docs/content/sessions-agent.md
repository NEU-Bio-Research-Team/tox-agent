A session is where work is kept. In a session you run analyses, ask the agent about them and follow the investigation: the trail of what the agent did, the evidence it read and the report it wrote.

## Asking the agent

Type a SMILES or a question into the chat box. A SMILES on its own is analysed directly, without a model. A question needs the agent, and the agent sends the question to an [AI model](/docs/ai-model).

When a session has several subjects, choose one before asking. The system does not choose for you, because changing the target or the ligand makes it a different case file.

## Every number is checked

Every number in the agent's answer is checked against the observation it came from, before the answer is stored. An answer that cannot be verified is replaced by a clearly marked fallback.

> [!NOTE] Checked does not mean correct
>
> The "Claims cross-checked against sources" banner means that each claim was compared with the source it cites. It does not mean the conclusion is scientifically correct.

## Viewing sources and verification

Under each answer, the **Sources and verification** link opens the results panel on the right: the stages before release, each claim, and the cited sources. See also [Four constraints of ToxAgent](/docs/principles).
