Read `/app/inputs/records.jsonl`. Each line is a JSON object with `unit`, `prompt` and `attachments` (an array of absolute file paths). The source data for this task are simulated. Answer every prompt, following its instructions exactly.

Write `/logs/artifacts/answers.jsonl` with one JSON object per line, containing exactly two string fields:

- `unit`: copied from the input
- `answer`: the entire response the prompt requests, including `ANSWER:` and any required `END`, with line breaks escaped as JSON

Include each unit once, with no unknown units or text outside the JSON objects. Any missing, repeated or invalid prediction scores the whole task zero.

Use only supplied inputs and local tools, without outside data.
