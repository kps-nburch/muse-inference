# Muse Glimmer 1.5 tokenizer resources

`chat_template.jinja` is the Glimmer 1.5 conversion template (SHA-256
`780c94a4164e4a0a1a59352055c174a40a1aab783a6a70352424675129fc0c41`).
It accepts `low`, `medium`, `high`, and `xhigh` reasoning effort; the default
is `xhigh`. Use this template with 1.5, not with Glimmer 1.0.

`tokenizer.json` and `tokenizer_config.json` are unchanged copies of the
[1.0 resources](../glimmer_1_0/README.md). The o200k pre-tokenizer, vocabulary,
special token IDs, and response parser are shared.

These are tokenizer resources, not model weights or a downloadable checkpoint.
The template can render a JSON-schema prompt hint. The current HTTP server does
not implement constrained JSON decoding and rejects `response_format.type=json_schema`.
