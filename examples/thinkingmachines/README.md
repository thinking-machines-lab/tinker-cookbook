# Thinking Machines (Tinker): publish each served model's facts in its model listing

- Upstream surface: Tinker https://thinkingmachines.ai/tinker/ (training plus
  beta serverless inference for Inkling-family models, per-token pricing by
  model and context length); SDK `thinking-machines-lab/tinker`, cookbook
  `thinking-machines-lab/tinker-cookbook`; Inkling model card publishes the
  generation behind the served models.
- Deliverables: `client/check.ts` (reference client, bun/node) and `server/`
  (a listing item whose `describedby` carries a model-layer facts document in
  the published shape, contract H4; fixture limits are illustrative except
  context).
- Integration point (host side): the model listing a Tinker client already
  reads — one descriptor per item from the serving route's own facts
  (H1-H5); client precedence is C4.
- Verification: `bun client/check.ts server/listing.json inkling` prints
  `{"model":"inkling","layer":"model","context":1000000,"output":8192}` with
  digest and size verified.
