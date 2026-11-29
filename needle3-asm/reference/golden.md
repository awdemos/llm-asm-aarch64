# Needle 3 — golden reference (N0)

From the JAX reference (`needle run --checkpoint checkpoints/needle3.safetensors
--temperature 0`), tools = `reference/sample_tools.json` (get_weather,
calculator).

## Prompt template

```
<|im_start|>user
<tools>[{"name":"get_weather","description":"Get the current weather for a city","parameters":{"type":"object","properties":{"city":{"type":"string","description":"The city name"}},"required":["city"]}},{"name":"calculator","description":"Evaluate a math expression","parameters":{"type":"object","properties":{"expr":{"type":"string"}},"required":["expr"]}}]</tools>
{QUERY}<|im_end|>
<|im_start|>assistant
```

## Examples (greedy)

| query | output |
|---|---|
| What's the weather in Paris? | `<tool_call>[{"name":"get_weather","arguments":{"city":"Paris"}}]</tool_call><|im_end|>` |
| What's the weather in Tokyo? | `<tool_call>[{"name":"get_weather","arguments":{"city":"Tokyo"}}]</tool_call><|im_end|>` |

The engine's generated tokens must match these (greedy). N0b will add
per-layer hidden states + logits for kernel-level verification.
