# Data formats

## Accepted client inputs (what `convert_to_jsonl.py` reads)

The client sends whatever they have; the converter auto-detects it:

- **CSV** — header columns matched case-insensitively:
  - ask: `question` | `q` | `prompt` | `instruction`
  - reply: `answer` | `a` | `completion` | `response` | `output`
  - optional context: `context` | `input`
- **JSON** — a list of objects, or `{"data": [ ... ]}`, each object using the keys above.
- **JSONL** — one such object per line.
- **TXT** — blank-line-separated blocks, each either `Q: ...\nA: ...` or
  first line = question, remaining lines = answer.

Blank and duplicate pairs are dropped automatically.

## Our canonical training JSONL (output)

Pick the dialect that matches the platform with `--format`.

### SageMaker / this repo (`--format sagemaker`, default)

Alpaca-style. This is also exactly what this repo's `data.py` consumes
(`instruction` + `output`), so the same files train locally or on SageMaker.

```jsonl
{"instruction": "What are your support hours?", "input": "", "output": "9am-5pm, Mon-Fri."}
{"instruction": "Reset my password", "input": "web app", "output": "Click Forgot Password on the login screen."}
```

For SageMaker JumpStart instruction fine-tuning, pair the JSONL with a
`template.json` that defines how fields become a prompt, e.g.:

```json
{
  "prompt": "Below is an instruction that describes a task. Write a response that appropriately completes the request.\n\n### Instruction:\n{instruction}\n\n### Response:\n",
  "completion": "{output}"
}
```

Keep this prompt string identical to this repo's `config.py` `PROMPT_TEMPLATE` and
to the serving Lambda — training and inference must use the same format.

### Bedrock (`--format bedrock`)

Bedrock text-to-text fine-tuning expects `prompt`/`completion`:

```jsonl
{"prompt": "What are your support hours?", "completion": "9am-5pm, Mon-Fri."}
{"prompt": "Reset my password\n\nweb app", "completion": "Click Forgot Password on the login screen."}
```

(The converter folds any `context` into the `prompt` for this dialect.)

Bedrock has per-model limits on record count and token length per record, and may
require a minimum number of training examples. Check the current limits for the
chosen base model before uploading; if the dataset is tiny, gather more pairs or
use the SageMaker path.

## Quality checklist before training

- At least a few hundred clean pairs for a useful domain fine-tune; a handful only
  proves the pipeline works, not domain accuracy.
- Consistent answer style/length (the model learns the style, not just facts).
- No contradictory duplicate answers to the same question.
- Hold out ~10% as validation (`--val-split 0.1`) to watch for overfitting.
